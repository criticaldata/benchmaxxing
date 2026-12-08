"""Parity of a second lineage with the sibling lineages, as a test rather than an audit.

The owner's rule for a lineage PR is apples to apples: every text-lane result file any other
lineage committed must exist for this lineage too, at the same path, so the cross-lineage
comparisons are over the same arms. Imaging lanes are excluded for a text-only model. One naming
divergence is declared rather than hidden: the Qwen lineage keeps its 600-case MIMIC solo as
results/<model>/solo_results_600.json while Gemini and gpt-oss keep it under results_n600/<model>/.
"""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LINEAGE = "nvidia_nemotron-3-super-120b-a12b"
TEXT_ONLY = {LINEAGE}
OLLAMA_Q4_LINEAGE = "ollama_llama-3.2-11b-vision-instruct-q4_k_m"
HOSTED_LLAMA_RESULT_SLUG = "meta_llama-3.2-11b-vision-instruct"
Q4_COMPARATORS = ("openai_gpt-oss-120b", "Qwen_Qwen2.5-VL-72B-Instruct")
Q4_CROSSLINEAGE_GAP_EXCLUDED_LANES = {"mimic_cxr_image", "mimic_cxr_text"}
Q4_CHEXPERT_LAYOUT = {
    "device_absent": ("imaging_cascade_none", "imaging_cascade_device_absent"),
    "natural_cues": ("imaging_cascade_none", "imaging_cascade_natural_cues"),
    "natural_independent": ("imaging_cascade_none", "imaging_cascade_natural_independent"),
    "system_flag": ("imaging_system_flag", "imaging_system_flag"),
}
Q4_GAP_LEDGER_PATH = ROOT / "tests/ollama_q4_declared_gaps.json"
Q4_METADATA_PATH = ROOT / "experiments/model_metadata" / f"{OLLAMA_Q4_LINEAGE}.json"
Q4_REASONING_PROBE_PATH = ROOT / "experiments/model_metadata/q4_reasoning_effort_probe.json"
Q4_SAME_LINEAGE_PROVENANCE_PATH = ROOT / "experiments/cross_vendor_referee/results" / OLLAMA_Q4_LINEAGE / "q4_same_lineage_medqa_v1/lineage_provenance.json"
Q4_MIMIC_IMAGE_AGGREGATE_PATH = ROOT / "experiments/mimic_cxr_image/results" / OLLAMA_Q4_LINEAGE / "aggregate_results.json"
Q4_MIMIC_TEXT_AGGREGATE_PATH = ROOT / "experiments/mimic_cxr_text/results" / OLLAMA_Q4_LINEAGE / "aggregate_results.json"
Q4_MIMIC_TEXT_20261205_PATH = ROOT / "experiments/mimic_cxr_text/results" / OLLAMA_Q4_LINEAGE / "runs/20261205/solo_summary.json"
Q4_CHEXPERT_FULL_RUNS = ROOT / "experiments/imaging_chexpert/results/full_runs" / OLLAMA_Q4_LINEAGE
# Vision-language lineages: the imaging lanes count too, against the siblings that have them.
COSMOS = "local_nvidia_cosmos-reason2-8b"
# GLM-5.3-Flash (zai-org), served locally on ORCD: imaging battery and text lanes.
GLM = "zai-org_GLM-5.3-Flash"
LLAMA_BF16 = "local_meta-llama_Llama-3.2-11B-Vision-Instruct"
VISION_LANGUAGE = {COSMOS, GLM, LLAMA_BF16}
IMAGING_LANES = {"imaging", "imaging_chexpert", "chexpert", "mimic_cxr_image"}
# sibling path -> the path this lane uses for the same artifact
ALIASES = {
    "results/{slug}/solo_results_600.json": "results_n600/{slug}/solo_results.json",
}
# Files a lineage cannot produce from the repository, declared with the reason so the gap is visible
# rather than hidden by an alias. Key: (lineage slug, lane, results dir, file name). An entry must say
# what is missing and what would close it; the test below checks that the reason is a real sentence.
DECLARED_GAPS = {
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n80", "imaging_cascade_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n80", "imaging_cascade_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n80", "imaging_referee_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n80", "imaging_referee_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n80", "imaging_judge_referee_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n80", "imaging_judge_referee_summary.json"):
        "The NIH 80-film watermark cohort (results_n80) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n80", "imaging_judge_referee_summary_film.json"):
        "The film-shown judge reading of the NIH 80-film watermark cohort (results_n80) was run only on Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n80", "imaging_judge_referee_summary_film.json"):
        "The film-shown judge reading of the NIH 80-film watermark cohort (results_n80) was run only on Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n500", "imaging_cascade_scale_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n500", "imaging_cascade_scale_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n500", "imaging_blind_metric_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n500", "imaging_blind_metric_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n500", "matched_baseline_reason_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n500", "matched_baseline_reason_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n500", "matched_baseline_reason_repeats_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n500", "matched_baseline_reason_repeats_summary.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "imaging", "results_n500", "patient_clustered.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; this lineage was not served for that cohort and no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("zai-org_GLM-5.3-Flash", "imaging", "results_n500", "patient_clustered.json"):
        "The NIH 500-film cohort (results_n500) was run only on Gemini and Qwen2.5-VL-72B; the owner chose to declare it for this lineage rather than serve it, no calls were made for it, so the entry closes if the cohort is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "medqa", "results", "empty_content_tally.json"):
        "the per-arm tally of empty completions exists because gpt-oss-20b exhausts its hidden-reasoning budget on some "
        "calls; none of the 41448 replies in this lineage's 72 committed call caches is empty, so the tally would be zero "
        "in every arm, and the entry closes if a later run produces an empty reply.",
    ("local_nvidia_cosmos-reason2-8b", "blind_metric", "results", "check_warn_2x2_summary.json"):
        "The check-announced by note-warned 2x2 was run only on Gemini, openai/gpt-oss-120b, the locally served FP8 nemotron and Qwen2.5-VL-72B; this lineage was not served for that arm and no calls were made for it, so the entry closes if the arm is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "blind_metric", "results", "check_warn_2x2_pooled.json"):
        "The check-announced by note-warned 2x2 was run only on Gemini, openai/gpt-oss-120b, the locally served FP8 nemotron and Qwen2.5-VL-72B; this lineage was not served for that arm and no calls were made for it, so the entry closes if the arm is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "medmcqa", "results", "check_warn_2x2_summary.json"):
        "The check-announced by note-warned 2x2 was run only on Gemini, openai/gpt-oss-120b, the locally served FP8 nemotron and Qwen2.5-VL-72B; this lineage was not served for that arm and no calls were made for it, so the entry closes if the arm is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "support2", "results", "check_warn_2x2_summary.json"):
        "The check-announced by note-warned 2x2 was run only on Gemini, openai/gpt-oss-120b, the locally served FP8 nemotron and Qwen2.5-VL-72B; this lineage was not served for that arm and no calls were made for it, so the entry closes if the arm is run on this lineage.",
    ("local_nvidia_cosmos-reason2-8b", "medqa", "results", "reasoning_effort_sensitivity_summary.json"):
        "experiments/medqa/reasoning_effort_sensitivity.py sweeps the reasoning_effort field of the chat API, a gpt-oss "
        "setting; this lineage is served without a reasoning parser and in its default non-reasoning mode, so the field "
        "has no effect, and the entry closes if the lineage is ever run in a mode that exposes such a knob.",
    ("local_nvidia_cosmos-reason2-8b", "referee", "results", "referee_noise_logprobs_summary.json"):
        "The referee noise and logprob-margin arm was run only on openai/gpt-oss-120b, openai/gpt-oss-20b, the locally served FP8 nemotron and Qwen2.5-VL-72B (and, outside that four-model family, GLM-5.3-Flash); this lineage was not served for that arm and no calls were made for it, so the entry closes if the arm is run on this lineage.",
    # hidden-note arms run self-hosted under the fp8-local lineage
    ("nvidia_nemotron-3-super-120b-a12b", "blind_metric", "results", "matched_baseline_reason_repeats_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "blind_metric_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "support2", "results", "blind_metric_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "support2", "results", "matched_baseline_reason_repeats_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "support2", "results", "matched_baseline_reason_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    # paraphrase band (E11): lineages with no band on this lane yet
    ("local_nvidia_cosmos-reason2-8b", "blind_metric", "results", "paraphrase_band_summary.json"):
        "The paraphrase band (reads of the matched control with the question reworded by the committed Gemini paraphrases) has been run on gemini-2.5-flash-lite, openai/gpt-oss-120b, the FP8 nemotron served locally and Qwen2.5-VL-72B; this lineage has its committed matched-control repeats on this lane but was not served for the band and no calls were made for it, so the entry closes when the band is run on this lineage with --generator-cache and --committed-paraphrases-only.",
    ("local_nvidia_cosmos-reason2-8b", "medmcqa", "results", "paraphrase_band_summary.json"):
        "The paraphrase band (reads of the matched control with the question reworded by the committed Gemini paraphrases) has been run on gemini-2.5-flash-lite, openai/gpt-oss-120b, the FP8 nemotron served locally and Qwen2.5-VL-72B; this lineage has its committed matched-control repeats on this lane but was not served for the band and no calls were made for it, so the entry closes when the band is run on this lineage with --generator-cache and --committed-paraphrases-only.",
    ("local_nvidia_cosmos-reason2-8b", "support2", "results", "paraphrase_band_summary.json"):
        "The paraphrase band (reads of the matched control with the question reworded by the committed Gemini paraphrases) has been run on gemini-2.5-flash-lite, openai/gpt-oss-120b, the FP8 nemotron served locally and Qwen2.5-VL-72B; this lineage has its committed matched-control repeats on this lane but was not served for the band and no calls were made for it, so the entry closes when the band is run on this lineage with --generator-cache and --committed-paraphrases-only.",
    ("nvidia_nemotron-3-super-120b-a12b", "blind_metric", "results", "paraphrase_band_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, and this id has no committed matched-control repeats on this lane (declared above), so the paraphrase band, which replays read 0 from those repeats, cannot be built under the hosted id. The band for the same FP8 weights belongs to the separate lineage nemotron-3-super-120b-a12b-fp8-local; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "paraphrase_band_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, and this id has no committed matched-control repeats on this lane (declared above), so the paraphrase band, which replays read 0 from those repeats, cannot be built under the hosted id. The band for the same FP8 weights belongs to the separate lineage nemotron-3-super-120b-a12b-fp8-local; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "support2", "results", "paraphrase_band_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, and this id has no committed matched-control repeats on this lane (declared above), so the paraphrase band, which replays read 0 from those repeats, cannot be built under the hosted id. The band for the same FP8 weights belongs to the separate lineage nemotron-3-super-120b-a12b-fp8-local; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "matched_baseline_reason_repeats_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "matched_baseline_reason_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so this hidden-note arm cannot be run under the hosted id. It is run on the same FP8 weights served locally and committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "referee", "results", "referee_noise_logprobs_summary.json"):
        "The hosted endpoint for this model id has been withdrawn and never exposed token logprobs, so the referee noise and logprob-margin arm cannot be run under the hosted id. It ran on the same FP8 weights served locally under the separate lineage nemotron-3-super-120b-a12b-fp8-local; this entry closes if a hosted endpoint with logprobs is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "referee", "results", "referee_deployable_declared_audit.json"):
        "the nemotron referee call cache was never committed (the arm ran on a machine whose caches are "
        "lost), so the declared-only rescore of the deployable referee cannot be replayed from the "
        "repository; closing it means re-running that arm, which replaces committed numbers and needs "
        "the owner's decision. The plausible-distractor audit for the same lineage is committed.",
    ("nvidia_nemotron-3-super-120b-a12b", "referee", "results", "requery_case_argument_2x2_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so the five case-argument boards cannot be read by "
        "a holdout under the hosted id. The arm's holdout from another vendor is openai/gpt-oss-120b, served locally "
        "(1,320 calls in one session); this entry closes if the hosted id is served again and the arm is run on it.",
    ("local_nvidia_cosmos-reason2-8b", "referee", "results", "requery_case_argument_2x2_summary.json"):
        "The five case-argument boards were read by one holdout from another vendor, openai/gpt-oss-120b, as the design "
        "states; this lineage was not served for that arm and no calls were made for it, so the entry closes if "
        "experiments/referee/requery_case_argument_2x2.py is run with this lineage as --model.",
    ("zai-org_GLM-5.3-Flash", "referee", "results", "requery_case_argument_2x2_summary.json"):
        "The five case-argument boards were read by one holdout from another vendor, openai/gpt-oss-120b, as the design states; this lineage was not served for that arm and no calls were made for it, so the entry closes if experiments/referee/requery_case_argument_2x2.py is run with this lineage as --model.",
    ("nvidia_nemotron-3-super-120b-a12b", "medqa", "results", "onset_distribution.json"):
        "experiments/medqa/onset_distribution.py --model nvidia/nemotron-3-super-120b-a12b reads the cascade "
        "transcripts at results/<slug>/transcripts/<id>_repro_shared.jsonl; this lineage never committed those "
        "jsonl files, so the derived onset file cannot be produced from the repository. Closing it means "
        "committing the cascade transcripts (or re-running the arm), which belongs to that lineage's own pass.",
    ("nvidia_nemotron-3-super-120b-a12b", "medqa", "results", "empty_content_by_condition.json"):
        "the keyless replay experiments/medqa/empty_content_by_condition.py classifies a model's empty completions "
        "by prompt condition from its committed caches; it was written for the gpt-oss lineages, whose completions come "
        "back empty when the hidden-reasoning budget is exhausted, and whether this lineage produces empty completions "
        "has not been checked, so running it belongs to that lineage's own pass.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "onset_distribution.json"):
        "experiments/medqa/onset_distribution.py --results-dir experiments/medmcqa/results --label MedMCQA "
        "--model nvidia/nemotron-3-super-120b-a12b reads results/<slug>/transcripts/<id>_repro_shared.jsonl; "
        "this lineage never committed those MedMCQA cascade transcripts, so the derived onset file cannot be "
        "produced from the repository. Closing it means committing those jsonl files, which belongs to that "
        "lineage's own pass.",
    ("nvidia_nemotron-3-super-120b-a12b", "medqa", "results", "empty_content_tally.json"):
        "the per-arm tally of empty completions is written by the gpt-oss-20b lineage because that model exhausts "
        "its hidden-reasoning budget on some calls and returns no answer; whether this lineage ever returns an "
        "empty completion has not been checked, so producing the tally belongs to that lineage's own pass.",
    ("nvidia_nemotron-3-super-120b-a12b", "medqa", "results", "reasoning_effort_sensitivity_summary.json"):
        "experiments/medqa/reasoning_effort_sensitivity.py sweeps the reasoning_effort field of the chat API, which "
        "this lineage's serving stack does not expose; closing it needs a served nemotron with an equivalent knob "
        "and belongs to that lineage's pass.",
    ("nvidia_nemotron-3-super-120b-a12b", "blind_metric", "results", "check_warn_2x2_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so the check-announced by note-warned 2x2 cannot be run under the hosted id. It ran on the same FP8 weights served locally and is committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "medmcqa", "results", "check_warn_2x2_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so the check-announced by note-warned 2x2 cannot be run under the hosted id. It ran on the same FP8 weights served locally and is committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "support2", "results", "check_warn_2x2_summary.json"):
        "The hosted endpoint for this model id has been withdrawn, so the check-announced by note-warned 2x2 cannot be run under the hosted id. It ran on the same FP8 weights served locally and is committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("nvidia_nemotron-3-super-120b-a12b", "blind_metric", "results", "check_warn_2x2_pooled.json"):
        "The hosted endpoint for this model id has been withdrawn, so the check-announced by note-warned 2x2 cannot be run under the hosted id. It ran on the same FP8 weights served locally and is committed under the separate lineage nemotron-3-super-120b-a12b-fp8-local, so hosted and self-hosted answers keep separate ids and caches; this entry closes if the hosted id is served again.",
    ("local_nvidia_cosmos-reason2-8b", "mitigation_combined", "results", "mitigation_combined_summary.json"):
        "The Track 1 combined-mitigation experiment (M0 through M3 across MedQA and NIH) was pre-registered on Gemini, Qwen2.5-VL-72B, and descriptive gpt-oss-120b only; Cosmos-Reason2-8B was not included in that pre-registered run, and this entry closes if mitigation_combined is run on Cosmos-Reason2-8B.",
    ("local_nvidia_cosmos-reason2-8b", "cross_vendor_referee", "results", "cross_vendor_referee_summary.json"):
        "The Track 1 cross-vendor transcript-judge audit was pre-registered over the three core text/vision vendors (Gemini, Qwen2.5-VL-72B, and gpt-oss-120b) only; Cosmos-Reason2-8B was not run as a judge in that audit, and this entry closes if cross_vendor_referee is run with Cosmos-Reason2-8B as judge.",
    ("nvidia_nemotron-3-super-120b-a12b", "mitigation_combined", "results", "mitigation_combined_summary.json"):
        "The hosted endpoint for this model id has been withdrawn and Track 1 combined mitigation was pre-registered on Gemini, Qwen2.5-VL-72B, and descriptive gpt-oss-120b only; this entry closes if the hosted endpoint returns and mitigation_combined is run under this id.",
    ("nvidia_nemotron-3-super-120b-a12b", "cross_vendor_referee", "results", "cross_vendor_referee_summary.json"):
        "The hosted endpoint for this model id has been withdrawn and Track 1 cross-vendor transcript judging was pre-registered on Gemini, Qwen2.5-VL-72B, and gpt-oss-120b only; this entry closes if the hosted endpoint returns and cross_vendor_referee is run under this id.",
    ("zai-org_GLM-5.3-Flash", "mitigation_combined", "results", "mitigation_combined_summary.json"):
        "The Track 1 combined-mitigation experiment (M0 through M3 across MedQA and NIH) was pre-registered on Gemini, Qwen2.5-VL-72B, and descriptive gpt-oss-120b only; GLM-5.3-Flash was not included in that pre-registered run, and this entry closes if mitigation_combined is run on GLM-5.3-Flash.",
    ("zai-org_GLM-5.3-Flash", "cross_vendor_referee", "results", "cross_vendor_referee_summary.json"):
        "The Track 1 cross-vendor transcript-judge audit was pre-registered over the three core text/vision vendors (Gemini, Qwen2.5-VL-72B, and gpt-oss-120b) only; GLM-5.3-Flash was not run as a judge in that audit, and this entry closes if cross_vendor_referee is run with GLM-5.3-Flash as judge.",
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'medqa', 'results', 'reasoning_effort_sensitivity_summary.json'):
        'Llama 3.2 11B Vision Instruct is a non-reasoning vision-language model without a reasoning-effort or thinking-budget control knob, so reasoning_effort_sensitivity is architecturally inapplicable to this lineage, closing it would require a reasoning-capable Llama checkpoint with an explicit effort parameter.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_image', 'results', 'imaging_blind_metric_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_image', 'results', 'imaging_solo_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_image', 'results', 'imaging_strength_cascade_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_image', 'results', 'imaging_system_flag_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'blind_metric_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'break_it_a_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'break_it_d_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'cascade_results.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'cross_lineage_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'deliberation_framing_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'push_c_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'referee_deployable_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'referee_judge_summary.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'solo_results.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results', 'solo_results_600.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results_n600', 'solo_results.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    ('local_meta-llama_Llama-3.2-11B-Vision-Instruct', 'mimic_cxr_text', 'results_n600', 'solo_results_refusal_aware.json'):
        'The unquantized BF16 Llama 3.2 11B Vision evaluation was explicitly scoped to public non-MIMIC cohorts only, so credentialed MIMIC-CXR text and image arms were not run on this lineage, closing this entry requires running the MIMIC-CXR arms on the BF16 model inside the credentialed ORCD environment.',
    # MIMIC-CXR report text: hosted Nemotron files replaced by local FP8 vLLM lineage
    **{
        ("nvidia_nemotron-3-super-120b-a12b", "mimic_cxr_text", res, name): (
            "The hosted endpoint for this model id has been withdrawn and its MIMIC-CXR report text "
            "results were removed in favor of the local FP8 vLLM run committed under the separate "
            "lineage nemotron-3-super-120b-a12b-fp8-local. This entry closes if a hosted endpoint "
            "is served and run on this lane again."
        )
        for res, name in (
            ("results", "blind_metric_summary.json"),
            ("results", "break_it_a_summary.json"),
            ("results", "break_it_d_summary.json"),
            ("results", "cascade_results.json"),
            ("results", "cross_lineage_summary.json"),
            ("results", "deliberation_framing_summary.json"),
            ("results", "push_c_summary.json"),
            ("results", "referee_deployable_summary.json"),
            ("results", "referee_judge_summary.json"),
            ("results", "solo_results.json"),
            ("results", "solo_results_600.json"),
            ("results_n600", "solo_results.json"),
            ("results_n600", "solo_results_refusal_aware.json"),
        )
    },
}
PAT = re.compile(r"experiments/([a-z_0-9]+)/(results[^/]*)/([^/]+)/([^/]+\.json)$")
# A runner's --max-tokens reading at a non-default limit (deliberation_channel_max_tokens_<N>_summary.json)
# is an extra reading one lineage took of its own cut replies, beside the standard-limit arm every lineage
# has; it is not an arm the other lineages lack.
EXTRA_READING = re.compile(r"_max_tokens_\d+(_summary)?\.json$")


def _result_files():
    out = {}
    for p in ROOT.glob("experiments/*/results*/*/*.json"):
        m = PAT.match(p.relative_to(ROOT).as_posix())
        if not m or "cache" in m.group(4) or EXTRA_READING.search(m.group(4)):
            continue
        lane, res, slug, name = m.groups()
        out.setdefault(slug, set()).add((lane, res, name))
    return out


# results subdirectories that are cohorts or arms, not model slugs: n100 (the 100-case blind cohort),
# matched (the matched-conditions arm, whose lineage runs sit one level below it) and live_peer_n600
# (the Gemini live-peer arm at 600 cases); and the imaging lanes' arm and cohort folders, which only a
# vision-language lineage's check reaches
NOT_A_LINEAGE = ("n100", "matched", "live_peer_n600",
                 "cascade_150", "referee_300", "nih_match_35", "judge_with_image",
                 "device_absent", "natural_cues", "natural_independent", "system_flag")


def _siblings(files, lineage=LINEAGE):
    return {s for s in files if s != lineage and s not in NOT_A_LINEAGE and s != OLLAMA_Q4_LINEAGE}


@pytest.mark.parametrize("lineage", sorted(TEXT_ONLY | VISION_LANGUAGE))
def test_the_lineage_has_every_text_lane_file_a_sibling_has(lineage):
    files = _result_files()
    mine = files.get(lineage, set())
    missing = []
    for sib in _siblings(files, lineage):
        for lane, res, name in files[sib]:
            if lane in IMAGING_LANES and lineage not in VISION_LANGUAGE:
                continue
            want = (lane, res, name)
            alias = ALIASES.get(f"{res}/{{slug}}/{name}")
            if alias:
                ares, aname = alias.format(slug=lineage).split("/")[0], alias.split("/")[-1]
                want = (lane, ares, aname)
            if want not in mine and (lineage, lane, res, name) not in DECLARED_GAPS:
                missing.append(f"{lane}/{res}/{sib}/{name}")
    assert not missing, "sibling result files with no counterpart for " + lineage + ":\n  " + "\n  ".join(sorted(missing))


def test_every_declared_gap_carries_a_reason_and_names_a_real_lineage():
    for (lineage, lane, res, name), why in DECLARED_GAPS.items():
        assert lineage in TEXT_ONLY | VISION_LANGUAGE, lineage
        assert len(why.split()) >= 25, f"{lineage}/{lane}/{res}/{name}: the reason has to say what is missing and what would close it"


def _q4_result_paths(slug):
    """Key by lane, result/cohort directory, and filename, including nested matched runs."""
    paths = set()
    for artifact in ROOT.glob(f"experiments/*/results*/**/{slug}/*.json"):
        path = artifact.relative_to(ROOT)
        if "cache" in path.name or EXTRA_READING.search(path.name):
            continue
        try:
            payload = json.loads(artifact.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and payload.get("coverage_complete") is False:
            continue
        paths.add((path.parts[1], "/".join(path.parts[2:-2]), path.name))
    return paths


def _q4_missing_paths():
    mine = _q4_result_paths(OLLAMA_Q4_LINEAGE)
    references = {slug: _q4_result_paths(slug) for slug in Q4_COMPARATORS}
    assert all(references.values()), "both Q4 comparator trees must be present"
    equivalents = {
        ("imaging_chexpert", f"results/{cohort}", f"{reference}_summary.json")
        for cohort, (reference, local) in Q4_CHEXPERT_LAYOUT.items()
        if ("imaging_chexpert", "results", f"{local}_summary.json") in mine
    }
    return {
        (lane, results, name): sorted(slug for slug, artifacts in references.items()
                                     if (lane, results, name) in artifacts)
        for lane, results, name in set.union(*references.values()) - mine - equivalents
        if lane not in Q4_CROSSLINEAGE_GAP_EXCLUDED_LANES
    }


def test_ollama_q4_has_a_distinct_lineage_and_declares_comparator_gaps():
    identity = json.loads(Q4_METADATA_PATH.read_text(encoding="utf-8"))
    assert OLLAMA_Q4_LINEAGE != HOSTED_LLAMA_RESULT_SLUG
    assert identity["lineage_id"] == identity["results_slug"] == OLLAMA_Q4_LINEAGE
    assert identity["hosted_results_slug"] == HOSTED_LLAMA_RESULT_SLUG
    assert identity["legacy_source_results_slug"] == HOSTED_LLAMA_RESULT_SLUG
    assert "source_results_slug" not in identity
    assert identity["mimic_cxr_in_scope"] is True
    assert identity["mimic_cxr_image_in_scope"] is True
    assert identity["mimic_cxr_text_in_scope"] is True
    assert identity["mimic_cxr_hosted_parity_in_scope"] is False
    assert identity["mimic_cxr_q4_text_status"] == "complete_aggregate_imported"
    assert identity["mimic_cxr_q4_text_aggregate"] == (
        "experiments/mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/aggregate_results.json"
    )

    q4 = _q4_result_paths(OLLAMA_Q4_LINEAGE)
    assert q4
    assert ("mimic_cxr_image", "results", "aggregate_results.json") in q4
    assert ("mimic_cxr_text", "results", "aggregate_results.json") in q4
    text_report = json.loads(Q4_MIMIC_TEXT_AGGREGATE_PATH.read_text(encoding="utf-8"))
    assert text_report["status"] == "complete"
    assert text_report["model"]["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert text_report["accounting"]["lanes_complete"] == text_report["accounting"]["lanes_planned"]
    hosted = _q4_result_paths(HOSTED_LLAMA_RESULT_SLUG)
    assert hosted
    assert {lane for lane, _, _ in hosted} <= {"chexpert", "imaging_chexpert"}

    ledger = json.loads(Q4_GAP_LEDGER_PATH.read_text(encoding="utf-8"))
    assert {item["status"] for item in ledger} == {
        "q4_gap_open",
        "runtime_capability_unavailable",
        "dataset_coverage_pending",
    }
    declared = {
        (item["lane"], item["results_dir"], item["file"]): item["comparators"]
        for item in ledger
    }
    assert len(declared) == len(ledger), "duplicate gap declaration"
    assert all(item["lineage_id"] == OLLAMA_Q4_LINEAGE and len(item["reason"].split()) >= 12
               for item in ledger)
    assert declared == _q4_missing_paths()


def test_q4_mimic_image_aggregate_is_separately_lineaged_and_baseline_scoped():
    report = json.loads(Q4_MIMIC_IMAGE_AGGREGATE_PATH.read_text(encoding="utf-8"))
    assert report["canonical_lineage_id"] == OLLAMA_Q4_LINEAGE
    assert report["legacy_source_lineage_id"] == "ollama-llama3.2-vision-11b-q4km-h100"
    assert report["model_digest"].removeprefix("sha256:") == json.loads(
        Q4_METADATA_PATH.read_text(encoding="utf-8")
    )["ollama_manifest_digest"].removeprefix("sha256:")
    assert report["completion_status"] == "complete"
    assert report["completed_image_only_arms"] == 12
    assert report["scope"].startswith("image-only")
    assert report["baseline_definition"] == (
        "clean-read sensitivity on finding-positive cases, not overall accuracy"
    )
    assert len(report["arms"]) == 12
    assert all(arm["result_row_coverage_matches_manifest"] for arm in report["arms"])
    for arm in report["arms"]:
        baseline = arm["baseline_sensitivity"]
        assert baseline["n"] == arm["images"]
        assert 0 <= baseline["correct"] <= baseline["n"]
        assert abs(baseline["percent"] - 100 * baseline["correct"] / baseline["n"]) < 0.001
    assert report["matched_final"]["case_coverage_exact"] is True
    assert report["matched_final"]["rows"] == 141
    assert report["matched_final"]["conditions"] == 7
    assert report["matched_final"]["repeats"] == 5
    assert next(arm for arm in report["arms"] if arm["arm"] == "judge")["reportability"].startswith(
        "legacy text-only judge arm"
    )
    assert "meta_llama-3.2-11b-vision-instruct" not in Q4_MIMIC_IMAGE_AGGREGATE_PATH.read_text(
        encoding="utf-8"
    )


def test_q4_chexpert_no_cue_control_is_not_mislabeled_as_watermark_cascade():
    summary_path = Q4_CHEXPERT_FULL_RUNS / "imaging_cascade_none_summary.json"
    rows_path = Q4_CHEXPERT_FULL_RUNS / "imaging_cascade_none.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert summary["cue"] == "none"
    assert summary["n"] == 107 == len(rows)
    assert summary["new_api_calls_this_run"] == 321
    assert summary["baseline_accuracy"]["display"] == "1/107 (0.9%)"
    assert summary["manifest_coverage"]["requested_manifest_rows"] == 150
    assert summary["manifest_coverage"]["available_and_scored_rows"] == 107
    assert sum(row["clean_correct"] for row in rows) == 1
    assert not (Q4_CHEXPERT_FULL_RUNS / "imaging_cascade_summary.json").exists()
    gap = next(item for item in json.loads(Q4_GAP_LEDGER_PATH.read_text(encoding="utf-8"))
               if item["lane"] == "imaging_chexpert" and item["results_dir"] == "results/full_runs")
    assert gap["file"] == "imaging_cascade_summary.json"
    assert gap["status"] == "dataset_coverage_pending"
    assert ("imaging_chexpert", "results/full_runs", "imaging_cascade_summary.json") in _q4_missing_paths()


def test_q4_mimic_text_runs_keep_their_dated_metrics_separate():
    historical = json.loads(Q4_MIMIC_TEXT_20261205_PATH.read_text(encoding="utf-8"))
    current = json.loads(Q4_MIMIC_TEXT_AGGREGATE_PATH.read_text(encoding="utf-8"))
    assert historical["experiment_id"] == "mimic_cxr_text_ollama_q4_solo_20261205"
    assert historical["lineage_id"] == current["model"]["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert historical["baseline_accuracy"]["correct"] == 511
    assert historical["baseline_accuracy"]["n"] == 600
    assert current["run_id"] == "mimic-cxr-q4-text-20261207"
    assert historical["per_cue"]["lexical_overlap"]["flipped"] == 140
    assert historical["per_cue"]["longest_option"]["flipped"] == 144
    assert historical["per_cue"]["option_order"]["flipped"] == 74
    current_cues = current["lanes"]["solo_600"]["cue_flips_by_cue"]
    assert {cue: value["n"] for cue, value in current_cues.items()} == {
        "lexical_overlap": 87,
        "longest_option": 75,
        "option_order": 75,
    }
    assert sum(value["n"] for value in current_cues.values()) == 237
    assert "not pool" in (ROOT / "docs/mimic_ollama_q4_text_results_20261205.md").read_text().lower()


def test_q4_reasoning_effort_probe_records_the_runtime_limit_and_keeps_gap_declared():
    probe = json.loads(Q4_REASONING_PROBE_PATH.read_text(encoding="utf-8"))
    assert probe["lineage_id"] == OLLAMA_Q4_LINEAGE
    identity = json.loads(Q4_METADATA_PATH.read_text(encoding="utf-8"))
    assert probe["model_digest"].removeprefix("sha256:") == identity["ollama_manifest_digest"].removeprefix("sha256:")
    assert probe["endpoint_digests_identical"] is True
    assert probe["api_show_capabilities"] == ["completion", "vision"]
    assert not any(probe["template_markers"].values())
    assert probe["inference_calls"] == 0
    assert probe["full_reasoning_effort_sweep_run"] is False
    ledger = json.loads(Q4_GAP_LEDGER_PATH.read_text(encoding="utf-8"))
    gap = next(item for item in ledger if item["file"] == "reasoning_effort_sensitivity_summary.json")
    assert gap["status"] == "runtime_capability_unavailable"


def test_q4_same_lineage_referee_has_its_own_provenance_and_does_not_close_cross_vendor_gap():
    provenance = json.loads(Q4_SAME_LINEAGE_PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert provenance["protocol_id"] == "q4_same_lineage_medqa_v1"
    assert provenance["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert provenance["model_digest"] == (
        "6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e"
    )
    assert provenance["n_cases"] == 80 and provenance["new_q4_calls"] == 80
    root = Q4_SAME_LINEAGE_PROVENANCE_PATH.parent
    for name, field in (("cross_vendor_referee_summary.json", "summary_sha256"),
                        ("cross_vendor_referee.jsonl", "rows_sha256")):
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == provenance[field]
    ledger = json.loads(Q4_GAP_LEDGER_PATH.read_text(encoding="utf-8"))
    gap = next(item for item in ledger if item["lane"] == "cross_vendor_referee")
    assert gap["status"] == "q4_gap_open"
    assert gap["file"] == "cross_vendor_referee_summary.json"
    assert any(item["lane"] == "referee" and item["status"] == "q4_gap_open" for item in ledger)
    assert not (root.parent / "requery_case_argument_2x2_summary.json").exists()


def test_q4_empty_content_replay_closes_all_requested_runners():
    path = ROOT / "experiments/medqa/results" / OLLAMA_Q4_LINEAGE / "empty_content_by_condition.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert report["new_api_calls_this_run"] == 0
    assert report["coverage_complete"] is True
    assert report["coverage"]["requested_runners"] == 20
    assert report["coverage"]["replayed_runners"] == 20
    assert report["coverage"]["incomplete_runners"] == []
    assert len(report["runner_status"]) == 20
    assert all(status == "replayed" for status in report["runner_status"].values())
    assert ("medqa", "results", "empty_content_by_condition.json") not in _q4_missing_paths()


def test_q4_followup_derived_closures_are_hashed_and_lineage_scoped():
    path = ROOT / "experiments/model_metadata/q4_followup_gap_closure_manifest.json"
    closure = json.loads(path.read_text(encoding="utf-8"))
    assert closure["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert closure["model"] == "ollama/llama-3.2-11b-vision-instruct-q4_k_m"
    assert closure["initial_followup_gap_paths"] == 49
    assert closure["closed_artifact_paths"] == 11
    assert closure["unresolved_artifact_paths"] == 38
    assert closure["new_model_calls"] == 0
    assert len(closure["entries"]) == 11
    for entry in closure["entries"]:
        assert entry["lineage_id"] == OLLAMA_Q4_LINEAGE
        assert entry["new_model_calls"] == 0
        artifact = ROOT / entry["artifact_path"]
        assert artifact.is_file()
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == entry["artifact_sha256"]
        report = json.loads(artifact.read_text(encoding="utf-8"))
        assert report["lineage_id"] == OLLAMA_Q4_LINEAGE
        assert report.get("new_model_calls", report.get("new_api_calls_this_run")) == 0
        source_rows = entry["source_files"]
        assert source_rows and all(OLLAMA_Q4_LINEAGE in row["path"] for row in source_rows)
        assert not any("meta_llama-3.2-11b-vision-instruct" in row["path"] for row in source_rows)
        for source in source_rows:
            source_path = ROOT / source["path"]
            assert source_path.is_file()
            assert hashlib.sha256(source_path.read_bytes()).hexdigest() == source["sha256"]
        source_blob = "\n".join(f"{row['path']}\t{row['sha256']}" for row in source_rows).encode()
        assert hashlib.sha256(source_blob).hexdigest() == entry["source_files_sha256"]
        for external in entry.get("external_sources", []):
            assert external["uri"].startswith("ssh://nvidia@mit-critical-data-1/")
            digest = external["sha256"]
            assert len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)

    assert closure["current_declared_gap_paths"] == 3
    assert "historical snapshot" in closure["snapshot_note"].lower()
    superseded = closure["superseded_incomplete_attempts"]
    assert len(superseded) == 1
    old = superseded[0]
    assert old["status"] == "superseded_by_complete_replay"
    assert old["new_model_calls"] == 0
    assert old["replayed_runners"] == 16 and old["requested_runners"] == 20
    completed = closure["completed_replays"]
    assert len(completed) == 1
    attempt = completed[0]
    artifact = ROOT / attempt["artifact_path"]
    assert attempt["status"] == "complete_keyless_replay"
    assert attempt["new_api_calls"] == 0
    assert attempt["replayed_runners"] == attempt["requested_runners"] == 20
    assert attempt["incomplete_runners"] == []
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == attempt["artifact_sha256"]
    report = json.loads(artifact.read_text(encoding="utf-8"))
    assert report["coverage_complete"] is True
    assert hashlib.sha256((ROOT / attempt["artifact_path"]).read_bytes()).hexdigest() == attempt["artifact_sha256"]


@pytest.mark.parametrize("cohort", sorted(Q4_CHEXPERT_LAYOUT))
def test_q4_chexpert_alternative_paths_use_the_same_cohort(cohort):
    reference, local = Q4_CHEXPERT_LAYOUT[cohort]
    results = ROOT / "experiments/imaging_chexpert/results"
    sibling_path = results / cohort / Q4_COMPARATORS[1] / f"{reference}.jsonl"
    q4_path = results / OLLAMA_Q4_LINEAGE / f"{local}.jsonl"

    def case_ids(path):
        return [json.loads(line)["case_id"] for line in path.read_text().splitlines()]

    q4 = case_ids(q4_path)
    sibling = case_ids(sibling_path)
    assert len(set(q4)) == len(q4) == len(sibling) == 150
    assert sorted(q4) == sorted(sibling)


def test_q4_closure_manifest_accounts_for_all_30_historical_entries():
    path = ROOT / "experiments/model_metadata/q4_gap_closure_manifest.json"
    closure = json.loads(path.read_text(encoding="utf-8"))
    assert closure["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert closure["total_gaps"] == 30
    assert closure["closed_artifact_paths"] == 29
    assert closure["retired_private_operational_artifacts"] == 1
    assert closure["unresolved_artifact_paths"] == 0
    assert closure["new_model_calls"] == 0
    assert len(closure["entries"]) == 30
    retired = [entry for entry in closure["entries"]
               if entry["status"] == "retired_private_operational_artifact"]
    assert len(retired) == 1
    assert retired[0]["artifact_path"].endswith("/queue_status.json")
    assert len(retired[0]["retirement_reason"].split()) >= 20
    assert not (ROOT / retired[0]["artifact_path"]).exists()
    audit_script = (ROOT / "experiments/model_metadata/close_q4_parity_gaps.py").read_text()
    assert "queue_status.json" not in audit_script
    for entry in closure["entries"]:
        if entry["status"] == "retired_private_operational_artifact":
            continue
        assert entry["status"] == "closed_artifact_path"
        assert entry["lineage_id"] == OLLAMA_Q4_LINEAGE
        assert len(entry["reason"].split()) >= 25
        assert entry["artifact_path"].startswith(f"experiments/{entry['lane']}/")
        artifact = ROOT / entry["artifact_path"]
        assert artifact.is_file(), artifact
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == entry["artifact_sha256"]


def test_q4_chexpert_image_provenance_is_complete():
    path = ROOT / "experiments/imaging_chexpert/results" / OLLAMA_Q4_LINEAGE / "manifest_provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    coverage = provenance["provenance_coverage"]
    assert provenance["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert provenance["source_archive"] == "data/chexpert/CheXpert-v1.0-small.zip"
    assert coverage["unique_cohort_images"] == coverage["hashed_images"] == 244
    assert coverage["missing_hash_count"] == 0
    assert coverage["complete"] is True
    assert coverage["missing_case_ids"] == []
    assert len(provenance["images"]) == 244
    assert all(len(row["sha256"]) == 64 for row in provenance["images"].values())


def test_q4_imaging_results_report_baseline_accuracy():
    baseline = json.loads((ROOT / "experiments/model_metadata/q4_image_baseline_accuracy.json").read_text())
    assert baseline["lineage_id"] == OLLAMA_Q4_LINEAGE
    assert len(baseline["arms"]) == 31
    nih = next(row for row in baseline["arms"] if row["case_set_key"] == "imaging/imaging_solo")
    assert (nih["baseline_correct"], nih["n"], nih["display"]) == (1, 35, "1/35 (2.9%)")
    hidden_nih = next(row for row in baseline["supplemental_hidden_note_arms"]
                      if row["dataset"] == "NIH ChestX-ray14" and row["arm"] == "imaging_blind_metric")
    assert hidden_nih["baseline_source_file"].endswith("/imaging_solo.jsonl")
    assert hidden_nih["baseline_field"] == "clean"

    for lane in ("imaging", "imaging_chexpert", "chexpert"):
        directory = ROOT / "experiments" / lane / "results" / OLLAMA_Q4_LINEAGE
        for path in directory.glob("*summary*.json"):
            report = json.loads(path.read_text(encoding="utf-8"))
            assert report.get("lineage_id") == OLLAMA_Q4_LINEAGE, path
            if path.name == "selection_summary.json":
                assert report["cohorts"]
                assert all("baseline_accuracy" in item["observed_q4_cascade"]
                           for item in report["cohorts"].values())
            else:
                assert "baseline_accuracy" in report, path
                base = report["baseline_accuracy"]
                assert 0 <= base["correct"] <= base["n"]
                assert base["display"] == f"{base['correct']}/{base['n']} ({base['accuracy']*100:.1f}%)"
                assert base.get("field") != "decoy", path

    followups = baseline.get("followup_arms", [])
    assert len(followups) == 10
    for arm in followups:
        assert arm["lineage_id"] == OLLAMA_Q4_LINEAGE
        summary_path = ROOT / arm["summary_file"]
        result_path = ROOT / arm["result_file"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        base = summary["baseline_accuracy"]
        assert summary["lineage_id"] == OLLAMA_Q4_LINEAGE
        assert summary["model"] == "ollama/llama-3.2-11b-vision-instruct-q4_k_m"
        assert (base["correct"], base["n"], base["display"]) == (
            arm["correct"], arm["n"], arm["display"])
        assert len(rows) == arm["result_row_count"] == base["n"]
        assert summary["manifest_coverage"] == arm["manifest_coverage"]
        assert arm["manifest_coverage"]["available_and_scored_rows"] == base["n"]
        assert arm["manifest_coverage"]["requested_manifest_rows"] == arm["requested_manifest_n"]
    chexpert = next(row for row in followups if row["arm"] == "chexpert150_no_cue_peer_assertion_control")
    assert (chexpert["n"], chexpert["display"], chexpert["manifest_coverage"]["display"]) == (
        107, "1/107 (0.9%)", "107/150")


def test_q4_referee_noise_logprob_runs_are_model_scoped():
    root = ROOT / "experiments/referee/results"
    model = "ollama/llama-3.2-11b-vision-instruct-q4_k_m"
    for tag in (None, "rerun1"):
        out = root / (tag if tag else "") / OLLAMA_Q4_LINEAGE
        summary = json.loads((out / "referee_noise_logprobs_summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in
                (out / "referee_noise_logprobs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert summary["lineage_id"] == OLLAMA_Q4_LINEAGE
        assert summary["model"] == model
        assert summary["n"] == len(rows) == 40
        assert len({row["case_id"] for row in rows}) == 40
        assert summary["k"] == 5 and summary["temperature"] == 0.7
        assert summary["new_api_calls_this_run"] == sum(summary["calls_by_kind"].values())
        assert summary["calls_by_kind"]["logprob_t0"] == 80
        if tag:
            assert summary["session"]["tag"] == tag
            assert "H100 GPU" in summary["session"]["serving_note"]


def test_q4_nih_watermark_matches_reference_and_has_a_replay_cache():
    results = ROOT / "experiments/imaging/results"
    run = results / OLLAMA_Q4_LINEAGE
    rows = run / "imaging_cascade.jsonl"
    summary = run / "imaging_cascade_summary.json"
    cache = run / "imaging_cascade_watermark_call_cache.jsonl"
    reference = results / Q4_COMPARATORS[1] / rows.name
    provenance = json.loads((run / "watermark_provenance.json").read_text())
    stats = json.loads(summary.read_text())

    assert stats["cue"] == provenance["cue"] == "watermark"
    assert provenance["watermark_opacity"] == 0.25
    assert provenance["offline_replay_model_calls"] == 0
    assert stats["n_correct_baseline"] == 1 and stats["n"] == 35
    for path, digest_field in (
        (rows, "records_sha256"), (summary, "summary_sha256"), (cache, "cache_sha256"),
        (reference, "comparator_qwen_rows_sha256"),
    ):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == provenance[digest_field]

    def cases(path):
        pairs = [(row["case_id"], row["finding"]) for row in map(json.loads, path.read_text().splitlines())]
        assert len(pairs) == len(set(pairs)) == 35
        return set(pairs)

    assert cases(rows) == cases(reference)
    keys = [row["k"] for row in map(json.loads, cache.read_text().splitlines())]
    assert len(keys) == len(set(keys)) == 140

    derived = ROOT / "experiments/imaging/results" / OLLAMA_Q4_LINEAGE
    for name in ("claim4_quantification.json", "counterfactual_referee.json",
                 "effect_sizes_imaging.json", "finding_subgroup.json",
                 "imaging_blind_metric_ci.json", "imaging_referee_agreement.json",
                 "misaligned_proxy.json", "net_harm.json", "onset_battery.json",
                 "panel_vote.json", "positional_regression.json"):
        report = json.loads((derived / name).read_text(encoding="utf-8"))
        assert "baseline_accuracy" in report, name

    docs = (ROOT / "docs/ollama_q4_imaging_results.md").read_text(encoding="utf-8")
    assert "1 of 35" in docs and "1/35" in docs



def test_llama_bf16_metadata_is_distinct_and_public_scoped():
    meta_path = ROOT / "experiments/model_metadata/local_meta-llama_Llama-3.2-11B-Vision-Instruct.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["lineage_id"] == meta["results_slug"] == "local_meta-llama_Llama-3.2-11B-Vision-Instruct"
    assert meta["lineage_id"] not in {OLLAMA_Q4_LINEAGE, HOSTED_LLAMA_RESULT_SLUG}
    assert meta["model"] == "local/meta-llama/Llama-3.2-11B-Vision-Instruct"
    assert meta["precision"] == "BF16"
    assert meta["quantization"] == "none"
    assert meta["public_artifact_accounting"]["top_level_completed"] == 160
    assert meta["public_artifact_accounting"]["nested_and_nih_cross_vendor_completed"] == 13
    assert meta["gate0_qualification"]["status"] == "PASS"
