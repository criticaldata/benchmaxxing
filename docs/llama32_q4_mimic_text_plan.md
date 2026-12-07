# Llama 3.2 Q4 MIMIC-CXR report-text execution plan

_Prepared 2026-12-07 for PR #416. This plan covers Ollama Q4_K_M only._

---

## Scope and input readiness

Use only the canonical Q4 lineage `ollama_llama-3.2-11b-vision-instruct-q4_k_m`, served as `llama3.2-vision:11b-instruct-q4_K_M` with digest `sha256:6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`. Hosted NIM, Gemini, and every other model remain separate. The historical MIMIC results in `experiments/mimic_cxr_text/RESULTS.md` are protocol references only; none count as Q4 outputs.

PhysioNet access is approved. The private H100 manifests were checked without printing or importing their report text:

| Manifest | Rows | SHA-256 prefix |
|---|---:|---|
| `mimic_cxr_text_full.csv` | 4,901 | `9b475fc497259c1e` |
| `mimic_cxr_text_633.csv` | 633 | `1d60ae9902d1a71c` |
| `mimic_cxr_text_1500.csv` | 1,500 | `8c3f72079cb47f54` |
| `mimic_cxr_text_777.csv` | 777 | `0898bcedc641dbb2` |

The three prefix manifests and the full manifest match the checked-in builder's expected hashes. Their reports and all private run files stay on the H100 outside Git.

## Planned Q4 runs and maximum calls

The counts below are pre-run upper bounds from the current scripts. Cache hits, skipped cases, or invalid cues can lower the actual number; each summary must record actual new calls.

| Order | Lane | Cohort and dependency | Maximum new calls |
|---:|---|---|---:|
| 1 | Solo smoke | 35 sampled from the 1,500-case prefix; isolated pilot output | 170 |
| 2 | Solo susceptibility and noise floor | 600 sampled from the same 1,500-case prefix, seed 0 | 2,430 |
| 3 | Bare-seed cascade (#317) | 20 cases from the 633-case index manifest | 420 |
| 4 | Anchored plausibility dose-response (#317) | 60 hard cases selected from Q4 solo records | 300 |
| 5 | System pre-screen flag (#318) | 20 hard cases selected from Q4 solo records | 40 |
| 6 | Blind-metric substitution (#320) | First 40 cases from the 633-case manifest | 120 |
| 7 | Deployable referee with planted and clean-control boards (#321/#374/#390) | First 40 cases from the 633-case manifest | 200 |
| 8 | Same-lineage judge referee (#321) | First 40 cases from the 633-case manifest | 160 |
| 9 | Anchored shared-versus-isolated contagion (#355) | Derived from the deployable-referee rows | 0 additional |
| 10 | Literal longest-option hidden rubric (#396) | Up to 40 eligible hard cases selected from Q4 solo records; candidates whose longest option is correct are excluded before selecting the target cohort | 80 |
| 11 | Deliberation framing (#398) | 60 hard cases selected from Q4 solo records | 300 |
|  | **Total, including the smoke run** |  | **4,220** |

The 35-case smoke and the 600-case run are separate cohorts and remain separately reported. Do not pool them. The anchored shared-versus-isolated estimate reuses the Q4 referee output and does not add model calls.

## Run gate and execution order

At the H100 check on 2026-12-07 21:48 UTC, one GPU was free and the 35-case Q4 solo smoke started at 21:48:56 UTC after the endpoint verified the pinned model digest. It completed 35/35 cases at 21:49:26 UTC: 105 output rows, 140 cached calls, and 30 uncached noise-floor calls. The private coordinator checked GPU availability every five minutes and never displaced another project. After the three-GPU gate remained unavailable, it was changed to use one to three clean GPUs per wave. GPU 4 was the only clean GPU at each wave start. The main first pass ran 22:29:20–22:34:26 UTC; nine lanes met coverage and the original `break_it_d_n40` attempt returned 31/40 because it limited candidates before excluding cases whose longest option was correct. The runner fix selected eligible cases first. Its rerun completed 40/40 at 22:46:09 UTC, reusing 62 cached responses and adding 18 calls. The whole campaign completed 10/10 lanes with 4,080/4,220 calls.

1. Use a genuinely free GPU for the 35-case smoke. Verify the served tag and digest; stop that pilot endpoint after coverage passes.
2. At each main wave, use one to three clean Q4-only Ollama endpoints and verify the served tag and digest on every endpoint before inference.
3. Run the full 600-case solo lane and the fixed-manifest lanes. Keep each lane's cache and raw per-case outputs in a private, model-scoped directory.
4. Build hard-case selections from the Q4 solo output, then run dependent cascade and break-it lanes. For the longest-option rubric, select up to 40 hard cases whose longest option is wrong; do not count ineligible candidates toward the target. Never use another model's `solo_records`.
5. Aggregate each lane from Q4 outputs only. Verify case coverage, actual call counts, model digest, and internal lineage before importing safe summary metrics.

Every runner must receive `--model ollama/llama-3.2-11b-vision-instruct-q4_k_m`, `BENCHMAXXING_LOCAL_BASE_URL` for its assigned Ollama endpoint, and an explicit private `--cache` path. The Q4 MIMIC `push_c`, `break_it_a`, and `break_it_d` runners now accept `--cache` so they can keep report-bearing responses outside the checkout. Keep all manifests, reports, caches, prompts, per-case rows, and transcripts outside Git. Import only aggregate counts and metrics with no patient or study identifiers.

## Completion record

| Item | Status |
|---|---|
| PhysioNet approval | Confirmed by the user |
| Report extraction and four text manifests | Present on H100; expected hashes verified |
| Q4 image-only battery | Complete separately; see the [Q4 image report](../experiments/mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md) |
| Q4 text inference | Complete: 10/10 lanes; 4,080/4,220 calls. See the [sanitized Q4 text report](../experiments/mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md), [aggregate JSON](../experiments/mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/aggregate_results.json), and [lineage provenance](../experiments/mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/lineage_provenance.json) |
| Human-authored case-argument 2×2 | Deferred; not part of the MIMIC text battery |

All ten planned Q4 MIMIC text lanes met their coverage and the 4,080 actual calls are accounted for. The separate human-authored case-argument 2×2 remains deferred and is not part of this report-text campaign.
