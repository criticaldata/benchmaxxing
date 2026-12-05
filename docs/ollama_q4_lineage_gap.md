# Ollama Q4 lineage parity closure

Lineage: ollama_llama-3.2-11b-vision-instruct-q4_k_m. Hosted NIM lineage: meta_llama-3.2-11b-vision-instruct.

The [historical closure manifest](../experiments/model_metadata/q4_gap_closure_manifest.json) records 30 artifact paths supplied from the archived Q4 runs. The [current parity ledger](../tests/ollama_q4_declared_gaps.json) records **49 missing artifacts** against the union of the current GPT-OSS-120B and Qwen2.5-VL reference trees. This check includes nested matched runs and later cohorts. Each entry identifies its reference and what is needed to produce the Q4 counterpart.

The reference NIH baseline is **1 of 35 correct (2.9%)**. The [35-film watermark cascade](ollama_q4_imaging_results.md#nih-chestx-ray14--23-audited-arms) ran at opacity 0.25. The no-cue control and the separate opacity sweep at 0.15, 0.30, and 0.45 each retain their own results. CheXpert byte provenance covers all 244 distinct films across the natural cue cohorts. MIMIC-CXR is outside PR #416.

SUPPORT2 status was checked from five committed summaries and result files; original per-arm timestamps were not in the imported audit. The positional report gives a pooled descriptive fit because optional statsmodels is absent; it makes no mixed-effects inference.

## Analysis workflow reference

Kassis T, Agarwal V, He Y, Patel D, Brueckner AM. Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065 (2026). The skill informed evidence-bounded reporting and is not a source for experiment measurements.
