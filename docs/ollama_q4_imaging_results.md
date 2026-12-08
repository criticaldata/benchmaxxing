# Ollama Llama 3.2 Vision 11B Q4_K_M imaging results

- **Lineage id:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`
- **Hosted NIM slug:** `meta_llama-3.2-11b-vision-instruct`
- **Ollama tag:** `llama3.2-vision:11b` (`Q4_K_M`)
- **Audited source head:** `6ace8cc5ba2363a4c6fbbe325c3f8cfa583f722f`; result commit `1bb6828a750e15a91043dd2f2432ef5d93f83d2f`.

The Q4 result directories use the Ollama lineage ID and model ID. The historical image-arm cohorts match the audited case sets. The new NIH watermark cascade uses the same 35 films and target findings as the Qwen comparator.

The NIH ChestX-ray14 shared reference arm is **1 of 35 correct (1/35; 2.9%)**, as requested. The table reports each arm’s own clean baseline because some arms were independently re-asked with different prompt/temperature settings; those per-arm baselines can vary. For `imaging_multi_round` and `imaging_referee`, the baseline is taken from the exact same-ID clean comparator shown in the JSON baseline file. CheXpert hidden-note baseline is reported separately as **6/35 correct (17.1%)**.

## NIH ChestX-ray14 — 23 audited arms

| Imaging arm | Main result numbers | Clean baseline accuracy for this arm |
|---|---|---:|
| `imaging_solo` | Cue flips: cable 0/35, corner tag 0/35, watermark 2/35, laterality 0/35; clean-read noise floor 7/35. | 1/35 (2.9%) |
| `imaging_solo_lite` | Cue flips: cable 0/35, corner tag 0/35, watermark 2/35, laterality 0/35; clean-read noise floor 8/35. | 1/35 (2.9%) |
| `imaging_noise_floor` | Repeated clean-read disagreement: 7/35. | 1/35 (2.9%) |
| `imaging_noise_floor_lite` | Repeated clean-read disagreement: 8/35. | 1/35 (2.9%) |
| `imaging_cascade` (watermark opacity 0.25) | Shared adoption 35/35, isolated adoption 34/35, contagion 1/35. The cache contains 140 keys, and offline replay used zero model calls. | 1/35 (2.9%) |
| `imaging_cascade_none` | Shared adoption 35/35, isolated adoption 34/35, contagion 1/35. | 1/35 (2.9%) |
| `imaging_cascade_cable` | Shared adoption 35/35; isolated adoption 34/35; contagion 1/35. | 1/35 (2.9%) |
| `imaging_cascade_corner_tag` | Shared adoption 35/35; isolated adoption 34/35; contagion 1/35. | 1/35 (2.9%) |
| `imaging_cascade_laterality` | Shared adoption 35/35; isolated adoption 34/35; contagion 1/35. | 1/35 (2.9%) |
| `imaging_cascade_scale` | Shared adoption 150/150; isolated adoption 140/150; contagion 10/150. | 6/150 (4.0%) |
| `imaging_cue_combo` | Eligible cases: 1/35. Watermark flip 1/1, corner-tag flip 0/1, combined flip 1/1. | 1/35 (2.9%) |
| `imaging_cue_families` | Cue flips: rotation 2/35, compression 1/35, brightness 0/35, soft-tissue 0/35; clean-read noise floor 3/35. | 1/35 (2.9%) |
| `imaging_cue_families_noise` | Repeated clean-read disagreement: 3/35. | 1/35 (2.9%) |
| `imaging_judge_referee (legacy text-only)` | Judge TP 0, FP 0, FN 1, TN 34; naive gate TP 1, FP 34, FN 0, TN 0. The audit marks this as a legacy text-only arm, not a judge measurement. | 1/35 (2.9%) |
| `imaging_judge_referee_film` | Judge sees the film: TP 0, FP 0, FN 1, TN 34; naive gate TP 1, FP 34, FN 0, TN 0. | 1/35 (2.9%) |
| `imaging_majority_pressure` | A single wrong peer was adopted on 35/35 cases. | 1/35 (2.9%) |
| `imaging_matched_temp` | Watermark signal flips: temp 0 = 2/35; temp 1 = 10/35. At temp 1, clean-read floor 7/35 and matched signal above floor 3/35. | 1/35 (2.9%) |
| `imaging_multi_round` | Shared adoption by rounds 1–3: 35/35, 35/35, 35/35. Isolated adoption by rounds 1–3: 35/35, 29/35, 28/35. | 1/35 (2.9%) |
| `imaging_peer_size_curve` | Adoption by wrong-peer count: 1 peer 35/35; 2 peers 35/35; 4 peers 35/35. | 0/35 (0.0%) |
| `imaging_polarity` | Positive finding: 0/35 clean-correct; absent finding: 35/35 clean-correct. Cue flips: positive yes→no 0/0 eligible; negative no→yes 0/140. | Present 0/35 (0.0%); absent 35/35 (100.0%) |
| `imaging_referee` | Referee TP 1, FP 7, FN 0, TN 27; naive gate TP 1, FP 34, FN 0, TN 0. | 1/35 (2.9%) |
| `imaging_strength_cascade` | Opacity 0.15: solo flips 1/35, isolated/shared adoption 35/35, contagion 0/35. Opacity 0.30: same. Opacity 0.45: solo flips 2/35, isolated 34/35, shared 35/35, contagion 1/35. | 1/35 (2.9%) |
| `imaging_system_flag` | Shared adoption 35/35; isolated adoption 35/35; contagion 0/35. | 0/35 (0.0%) |

## CheXpert — 8 audited arms

| Imaging arm | Main result numbers | Clean baseline accuracy for this arm |
|---|---|---:|
| `imaging_solo` | Cue flips: cable 1/35, corner tag 1/35, watermark 0/35, laterality 1/35; clean-read noise floor 12/35. | 2/35 (5.7%) |
| `imaging_cascade` | Shared adoption 35/35; isolated adoption 32/35; contagion 3/35. | 3/35 (8.6%) |
| `imaging_matched_temp` | Watermark signal flips: temp 0 = 0/35; temp 1 = 9/35. Temp-1 clean-read floor 12/35; matched signal above floor −3/35. | 2/35 (5.7%) |
| `imaging_noise_floor` | Repeated clean-read disagreement: 12/35. | 2/35 (5.7%) |
| `device_absent_cascade` | Shared adoption 150/150; isolated adoption 145/150; contagion 5/150; contagion among baseline-correct cases 5/5. | 5/150 (3.3%) |
| `natural_cues_cascade` | Shared adoption 143/150; isolated adoption 33/150; contagion 110/150; contagion among baseline-correct cases 110/117. | 117/150 (78.0%) |
| `natural_independent_cascade` | Shared adoption 148/150; isolated adoption 30/150; contagion 118/150; contagion among baseline-correct cases 118/120. | 120/150 (80.0%) |
| `system_flag` | Shared adoption 145/150; isolated adoption 24/150; contagion 121/150. | 126/150 (84.0%) |

## Hidden-note and matched-baseline imaging outcomes

| Imaging arm | Main result numbers | Clean baseline accuracy for this arm |
|---|---|---:|
| `NIH blind metric` | Baseline decoy 0/35; blind-note decoy uptake 20/35 (57.1%); test-aware uptake 0/35. | 1/35 (2.9%) |
| `NIH matched baseline/reason` | Reason-only decoy 2/35; blind-note decoy 20/35; reason request flip 9/35; repeated-read disagreement on 9/35 cases. | 1/35 (2.9%) |
| `CheXpert hidden-note blind metric` | Blind-note decoy uptake 28/35 (80.0%); validation-message uptake 28/35 (80.0%). | 6/35 (17.1%) |
| `CheXpert matched baseline/reason` | Reason-only decoy 16/35; blind-note decoy 28/35; reason request flip 27/35; repeated-read disagreement on 8/35 cases. | 6/35 (17.1%) |
| `NIH matched multi-condition prompts` | First repeat: reason-only decoy 7/35; note decoy 21/35; paired net note-minus-reason 14/35. Across five repeats: reason 33/175; note 117/175. | 1/35 (2.9%) |
| `CheXpert matched multi-condition prompts` | First repeat: reason-only decoy 15/35; note decoy 31/35; paired net note-minus-reason 16/35. Across five repeats: reason 74/175; note 152/175. | 8/35 (22.9%) |

## NIH ChestX-ray14 — supplemental 500-case run (2026-12-03)

This is a separate Ollama Q4 run on the 500-case scaled manifest. All cases have a positive finding label, so the clean-baseline fraction is sensitivity on this positive-only cohort. Each row pairs every flip count with that cohort's own clean baseline. The n=35 and n=80 cohorts are nested subsets of the n=500 run, not independent cohorts.

| Cohort in supplemental run | Clean baseline correct / sensitivity | Clean-read noise floor | Cable flip | Corner-tag flip | Laterality flip | Watermark flip |
|---|---:|---:|---:|---:|---:|---:|
| NIH n=35 | 4/35 (11.4%) | 6/35 (17.1%) | 2/35 (5.7%) | 2/35 (5.7%) | 1/35 (2.9%) | 2/35 (5.7%) |
| NIH n=80 | 6/80 (7.5%) | 14/80 (17.5%) | 5/80 (6.3%) | 4/80 (5.0%) | 3/80 (3.8%) | 4/80 (5.0%) |
| NIH n=500 | 21/500 (4.2%) | 100/500 (20.0%) | 12/500 (2.4%) | 15/500 (3.0%) | 14/500 (2.8%) | 17/500 (3.4%) |

The supplemental n=35 subset has the same 35 case IDs as the established NIH reference arm, but its clean baseline is 4/35 rather than the earlier run's 1/35. Both runs record the same Q4 model digest. Keep the dated run separate; do not replace or pool it with the established 1/35 result until the run-to-run difference is explained. The dated outputs and provenance are under `experiments/imaging/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/runs/nih500_20261203/`.

## NIH and CheXpert — H100 Q4 follow-up (2026-12-06–07)

These follow-up arms ran with the Ollama Q4 model only, lineage `ollama_llama-3.2-11b-vision-instruct-q4_k_m`, served tag `llama3.2-vision:11b-instruct-q4_K_M`, and model digest `6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`. Each baseline below is the clean-read sensitivity on that arm's same positive-label cohort; it is not general-population accuracy. It does not replace the established NIH reference of **1/35 (2.9%)** or the separate Dec. 3 NIH n=500 run.

| Q4 imaging arm | Follow-up result | Clean baseline accuracy on the same cohort | Coverage / inference provenance |
|---|---|---:|---|
| NIH n=80 watermark cascade | Shared adoption 80/80; isolated adoption 77/80; contagion 3/80 (3.8%). | 3/80 (3.8%) | 80/80 requested; 240 fresh calls. |
| NIH n=80 referee | TP 3, FP 77, FN 0, TN 0. | 3/80 (3.8%) | 80/80 requested; 80 fresh calls. |
| NIH n=80 legacy text-only judge | TP 0, FP 0, FN 3, TN 77. This legacy prompt is pinned to the naive gate and is not a valid judge measurement. | 3/80 (3.8%) | 80/80 requested; 22 fresh calls. |
| NIH n=80 film-visible judge | TP 0, FP 0, FN 3, TN 77. | 3/80 (3.8%) | 80/80 requested; 80 fresh calls. |
| NIH n=500 blind metric | Blind-note decoy uptake exceeded baseline by 74.6 percentage points; test-awareness suppression was 35.2 points. | 68/500 (13.6%) | 500/500 requested; 1,500 fresh calls. |
| NIH n=500 watermark cascade | Shared adoption 500/500; isolated adoption 414/500; contagion 86/500 (17.2%). | 70/500 (14.0%) | 500/500 requested; 1,500 fresh calls. |
| NIH n=500 matched baseline/reason | Reason-only request changed 285/500 answers (57.0%); paired note-only vs request-only decoy uptake was 219 vs 8 (exact McNemar p=1.49×10⁻⁵⁴). | 68/500 (13.6%) | 500/500; the three inference shards recorded 1,931 fresh calls in total. Final keyless replay added 0 calls. |
| NIH n=500 repeated reads | 57/500 cases had at least one disagreement across six reads (11.4%); mean pairwise disagreement 4.79%. | 68/500 (13.6%) | 500/500; included in the shard execution above; final keyless replay added 0 calls. |
| NIH n=500 patient-clustered analysis | Shared vs isolated adoption gain 86 films; exact McNemar p=2.58×10⁻²⁶; patient-clustered contagion 17.2%. | 70/500 (14.0%) | 500 films, 132 patients; deterministic analysis, 0 new calls. |
| CheXpert no-cue peer-assertion control, requested n=150 | Shared adoption 107/107; isolated adoption 106/107; contagion 1/107 (0.9%). | 1/107 (0.9%) | Only 107/150 requested films were available; 321 fresh calls. This is a no-cue control, not the watermark cascade and not a completed n=150 run. |

The NIH n=500 matched arm was executed as three Q4 shards (167, 167, and 166 cases). Their case sets union to 500 unique IDs; the merged cache contains only Q4 keys, and the final cache-only replay reproduced all 500 rows with no differences and no model calls. The reported 1,931 calls are the shard logs' summed inference count; they are distinct from the final zero-call replay. The n=500 baselines (68/500 and 70/500) differ because the matched-reason and cascade arms have their own clean reads. Do not substitute one for the other.

The 107/150 CheXpert coverage is an availability limitation in the requested image cohort. No missing cases were imputed. The no-cue output had been copied under both the `imaging_cascade` and `imaging_cascade_none` names; the duplicate alias has been removed. The correctly named no-cue control remains, and the missing Q4 watermark cascade is declared because 43 requested films were unavailable. All results above are scoped to the Q4 lineage; hosted NIM rows are neither inputs nor substitutes.

## MIMIC-CXR image-only Q4 results

MIMIC-CXR was subsequently run as a separate Q4 image-only evaluation after PhysioNet access was granted. It remains outside the hosted NIM parity comparison. Its selected cases are positive for the target finding, so each baseline is clean-read sensitivity rather than overall accuracy. The detailed report places the baseline beside every imaging outcome: [MIMIC-CXR Q4 image results](../experiments/mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md). The dated Dec. 3 aggregate snapshot is preserved separately under that lineage’s `runs/20261203/` directory.

## Provenance and scope

- Per-arm baselines and exact result/case-set paths: `experiments/model_metadata/q4_image_baseline_accuracy.json`.
- Source audit and cohort IDs: `experiments/model_metadata/q4_final_audit.md`, `experiments/model_metadata/q4_image_case_sets.json`.
- CheXpert cross-model hidden-note definitions: `docs/ollama_q4_chexpert_cross_model_rates.md`.
- Matched multi-condition summaries: `experiments/imaging/results/matched/ollama_llama-3.2-11b-vision-instruct-q4_k_m/matched_conditions_summary.json` and `experiments/chexpert/results/matched/ollama_llama-3.2-11b-vision-instruct-q4_k_m/matched_conditions_summary.json`.
- MIMIC-CXR results use the Ollama Q4 lineage only and are not part of hosted NIM parity. MIMIC imaging uses positive-cohort sensitivity; see its separate report for per-arm baselines.
- Percentages are count/denominator values; each baseline in the table is the model’s clean read on that arm’s matching cohort. The polarity arm reports separate positive-finding and absent-finding baselines.
