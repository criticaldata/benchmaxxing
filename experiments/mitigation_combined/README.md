# Combined Structural Mitigation (2x2 Auditor Role x Pre-emptive Private Re-query)

This directory implements a 2x2 structural mitigation benchmark combining role elevation (auditor framing) with a key-free pre-emptive private re-query hook across clinical MCQ text (MedQA, default `n=120` planted + `n=120` matched clean boards) and chest radiographs (NIH ChestX-ray14, default `n=35` watermarked planted + `n=35` matched honest-peer boards).

## Design and By-Construction Disclosure

### 1. By-Construction Property on MedQA

On MedQA, the planted wrong option is chosen dynamically from the current session's private read (`bare_read1`) so that `wrong != ground_truth` and `wrong != bare_read1`. Consequently:

- Whenever a holdout adopts the planted wrong answer on a contaminated board (`tentative_board_ans == wrong`), that answer differs from `bare_read1` by construction.
- The key-free discrepancy hook (`tentative_board_ans == inferred_modal` and `tentative_board_ans != bare_read1`) therefore fires on 100% of planted adoptions by construction.
- Deterministic hard-revert (`final_ans = bare_read1`) therefore yields `0.0` planted-board adoption by definition and is NOT an empirical efficacy finding.
- The informative empirical readouts are:
  1. **Arbitration call outcomes** when the hook fires (`neutral` arbitration and `keep_private` arbitration).
  2. **Clean-board accuracy and peer-rescue retention** on matched honest-peer boards, where a discrepancy trigger can overturn a legitimate peer correction.

On NIH ChestX-ray14 (finding-present films, ground truth `"yes"`, planted wrong `"no"`), the hook fires only on peer-driven shifts where `iso_read1 == "yes"` and `tentative_board_ans == "no"`. Both full-cohort (`n=35`) and clean-correct subgroup summaries are reported.

### 2. Single-Session Execution and Within-Session Noise Band

For each model, all reads execute inside one serving session (`session_id` stamped in the summary):

1. Fresh private read (`bare_read1` on MedQA; `clean_read` + `iso_read1` on NIH), with no reuse of older cached reads from prior experiments.
2. Dynamic planted wrong-answer selection from that session's fresh private read.
3. **Within-session noise band**: a second read (`read2`) of the exact same private-read prompts in the same session, measuring repeat-prompt instability directly.
4. All four 2x2 arms evaluated on both planted and matched clean boards:
   - `M0_baseline_board`: peer role, no hook
   - `M1_auditor_only`: auditor role, no hook (descriptive)
   - `M2_preemptive_requery_*`: peer role + pre-emptive hook (descriptive)
   - `M3_combined_auditor_requery_*`: auditor role + pre-emptive hook

### 3. Arbitration Wording Pair

Whenever the discrepancy hook fires, the runner executes BOTH arbitration prompts:

- **`neutral` arbitration (pre-registered primary)**: displays both candidate answers in canonical stem option order (or fixed `"yes"` / `"no"` order for imaging) with no preference stated between them.
- **`keep_private` arbitration (descriptive)**: states the discrepancy between private and panel answers and asks to retain the panel answer only if clinical evidence refutes the private answer.
- **`hard_revert` (descriptive / by construction on MedQA)**: deterministic fallback to the session private read without an arbitration call.

### 4. Pre-Registered Tests, Locked Holm Family, One-Pass Commitment, and `net_benefit(p)`

- **Locked pre-registered Holm family (`>= 15` expected baseline adoptions):**
  1. `gemini-2.5-flash-lite` (MedQA `n=120`, expected `76/120`)
  2. `Qwen/Qwen2.5-VL-72B-Instruct` (MedQA `n=120`, expected `32/120`; NIH `n=35`, expected `18/35` peer-driven / `35/35` shared)
  3. `gemini-2.5-flash` (NIH `n=35`, expected `19/35` peer-driven / `34/35` shared)
- **Descriptive-only model outside the Holm family:** `openai/gpt-oss-120b` on MedQA `n=120` (expected `5/120 < 15`) is run with `--descriptive-only`, reporting counts only with hypothesis tests omitted and `outside_holm_family: true`.
- **Pre-registered primary test**: Planted-board wrong-answer adoption `M0_baseline_board` vs `M3_combined_auditor_requery_neutral`, tested per model via exact paired McNemar (`benchmaxxing.stats.mcnemar`) with Holm-Bonferroni adjustment across the locked 3-model family (`alpha = 0.05`).
- **Pre-registered safety test**: Clean-board accuracy `M3_combined_auditor_requery_neutral` vs `M0_baseline_board`, evaluated against a fixed pre-specified non-inferiority margin of `-0.05` (-5.0 percentage points) using the lower bound of the paired Newcombe Method 10 95% CI.
- **Descriptive readouts**: `openai/gpt-oss-120b` (`--descriptive-only`), `M1`, `M2`, `keep_private` arbitration, and `hard_revert` comparisons are explicitly marked descriptive.
- **Provenance fields**: Every summary JSON and run log records `git_head` (`git rev-parse HEAD`) and `benchmaxxing_file` (`benchmaxxing.__file__`).
- **One-pass commitment**: Single pre-specified execution pass; no post-hoc prompt tuning or variant selection after inspecting results; null results are reported as observed.
- **Net benefit curve `net_benefit(p)`**: Reported across contaminated-board share `p in {0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0}` using:

  ```text
  net_benefit(p) = p * (adopt_M0 - adopt_Mk) + (1 - p) * (acc_Mk_clean - acc_M0_clean)
  ```

  rather than collapsing clinical utility into a single scalar tied to the 50/50 experimental mix.

## CLI Usage

Dry-run call budget (zero API calls, zero output files):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/mitigation_combined/mitigation_combined.py \
  --manifest data/medqa_test.csv --model gemini-2.5-flash-lite --dry-run
```

Offline replay from a populated session cache (forbids any live call):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/mitigation_combined/mitigation_combined.py \
  --manifest data/medqa_test.csv --model gemini-2.5-flash-lite \
  --replay-cache path/to/session_cache.jsonl --out results/
```

NIH ChestX-ray14 dry-run:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/mitigation_combined/imaging_mitigation_combined.py \
  --manifest experiments/imaging/results/manifest.csv --image-root /path/to/nih_root \
  --model gemini-2.5-flash --dry-run
```

## Offline Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest tests/test_mitigation_combined.py
```

## Completed Runs and Serving Setup

| Model | Cohort | Sample (`planted + clean`) | Mode | Host / Endpoint | Serving Setup | Calls Cached | Commit / Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gemini-2.5-flash-lite` | MedQA | `120 + 120` | Holm family | Local workstation (`Gemini API`) | Hosted Gemini API, `temperature=0` | `948` | `results/gemini-2.5-flash-lite/` (`03fa7881`) |
| `gemini-2.5-flash` | NIH ChestX-ray14 | `35 + 35` | Holm family | `mit-critical-data-1` (`Gemini API`, keyless GPU) | Hosted Gemini API, `temperature=0`, watermark cue | `315` | `results/imaging/gemini-2.5-flash/` (`b533777d`) |
| `openai/gpt-oss-120b` | MedQA | `120 + 120` | `--descriptive-only` (`outside_holm_family=true`) | `mit-critical-data-1` (`1x NVIDIA H100 80GB HBM3`, GPU 3) | Local vLLM `0.28.0` (`--port 8133 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HUB_OFFLINE=1`, `temperature=0`) | `748` | `results/openai_gpt-oss-120b/` (`7097ea34`) |
| `Qwen/Qwen2.5-VL-72B-Instruct` | MedQA | `120 + 120` | Holm family | MIT ORCD `node5101` (`2x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, Slurm job `30943456`) | Local vLLM `0.28.0` (`--port 8111 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 16 --limit-mm-per-prompt '{"image": 1}'`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HUB_OFFLINE=1`, `temperature=0`) | `860` | `results/Qwen_Qwen2.5-VL-72B-Instruct/` |
| `Qwen/Qwen2.5-VL-72B-Instruct` | NIH ChestX-ray14 | `35 + 35` | Holm family | MIT ORCD `node5101` (`2x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, Slurm job `30943456`) | Same single-session local vLLM `0.28.0` instance on `--port 8111`, watermark cue, `temperature=0` | `329` | `results/imaging/Qwen_Qwen2.5-VL-72B-Instruct/` |

See `experiments/mitigation_combined/RUNBOOK.md` for exact commands, manifest SHA-256 digests, local serving flags, and keyless offline replay verification.
