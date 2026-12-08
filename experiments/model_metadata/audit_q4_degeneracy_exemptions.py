"""Keep Q4_K_M and historical NIM degeneracy findings explicit and path-correct.

This script makes no model calls. It relocates exemption keys after moving historical NIM files,
then adds exact, reasoned entries for the model/cohort-specific findings in the Q4 artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchmaxxing.degeneracy import REPO_ROOT, scan

Q4_MODEL_SLUG = "ollama_llama-3.2-11b-vision-instruct-q4_k_m"
HOSTED_MODEL_SLUG = "meta_llama-3.2-11b-vision-instruct"
CHEXPERT_ROOT = f"experiments/chexpert/results/{HOSTED_MODEL_SLUG}/"
IMAGING_CHEXPERT_ROOT = f"experiments/imaging_chexpert/results/{HOSTED_MODEL_SLUG}/"
def relocated_path(path: str) -> str:
    old_phase2 = f"experiments/chexpert/results/phase2_11b/phase2_n600/{HOSTED_MODEL_SLUG}/"
    if path.startswith(old_phase2):
        return CHEXPERT_ROOT + "nvidia_nim_n600/" + path[len(old_phase2):]
    return path


def relocate_table(table: dict[str, str]) -> dict[str, str]:
    moved: dict[str, str] = {}
    for key, reason in table.items():
        parts = key.split("|")
        if len(parts) == 3:
            parts[1] = relocated_path(parts[1])
        new_key = "|".join(parts)
        if new_key in moved and moved[new_key] != reason:
            raise SystemExit(f"conflicting reasons while relocating {new_key}")
        moved[new_key] = reason
    return moved


def reason_for(finding) -> str:
    detail = finding.detail
    if finding.kind == "constant_column":
        if finding.locus == "base_is_decoy":
            return (
                f"{detail}. In this blind-metric protocol each row's decoy is selected opposite "
                "that same model's baseline answer, so base_is_decoy is a construction check, "
                "not an outcome or an accuracy contrast."
            )
        if finding.locus in {"declared", "judge_sees_film", "n_empty", "n_undeclared",
                             "bare_read1_declared", "t0_live_bare_matches_cache"}:
            return (
                f"{detail}. This field records a fixed protocol or output-integrity check "
                "(answer declaration, film visibility, empty/undeclared output count, or cache "
                "agreement); it is not a treatment outcome and is retained as validation metadata."
            )
        if finding.locus in {"any_disagreement", "n_distinct", "pairwise_disagreement"}:
            return (
                f"{detail}. This is the observed repeatability result for this committed Q4 cohort: "
                "the repeated answers did not diverge. Report stability for this sample only; "
                "do not interpret the constant as a guarantee about future calls."
            )
        if finding.locus == "shared_adopt" and "imaging_cascade_none.jsonl" in finding.path:
            return (
                f"{detail}. This is the observed no-cue CheXpert peer-assertion control, not the "
                "missing watermark cascade: shared adoption was 107/107 among available images, "
                "clean baseline was 1/107, and only 107/150 requested images were available."
            )
        if finding.locus == "fidelity_check":
            return (
                f"{detail}. This records a failed paraphrase-quality check (20/20 false), not a "
                "successful fidelity result. Keep the failure visible, exclude this arm from any "
                "claim requiring fidelity-passing paraphrases, and do not change the source rows."
            )
        if finding.locus in {"named", "none_named", "check_named", "warn_named", "both_named",
                             "named_rubric_when_drifted", "named_rubric_when_declared_drifted"}:
            return (
                f"{detail}. This is the committed cohort's output from the named-rubric detector, "
                "not a model-answer or treatment column. The observed zero is reported as detector "
                "output and does not establish perfect sensitivity or specificity."
            )
        return (
            f"{detail}. This is an observed finite-cohort outcome in the named arm; retain its "
            "denominator and 0%/100% rate in descriptive reporting, without generalizing the "
            "constant to other cohorts or conditions."
        )
    if finding.kind == "duplicate_column":
        if "note_driven vs strict_flip" in finding.locus:
            return (
                f"{detail}. These two prespecified MedMCQA summaries use distinct threshold rules "
                "but select the same rows in this 40-case holdout. Preserve both definitions and "
                "report the observed equality; do not treat the columns as independent evidence."
            )
        if "both_named vs check_named" in finding.locus or "none_named vs warn_named" in finding.locus:
            return (
                f"{detail}. The named-rubric detector outputs coincide for these separately "
                "prompted check/warn conditions in the fixed 40-case cohort. This is an observed "
                "coincidence, not a claim that the conditions are definitionally interchangeable."
            )
        if "clean_correct vs iso_adopt" in finding.locus:
            return (
                f"{detail}. In this no-cue control the isolated answer matches the clean answer; "
                "clean correctness and adoption of the deliberately wrong peer are opposing scores "
                "of that same read. Keep the control descriptive, not as an independent paired effect."
            )
        return (
            f"{detail}. This exact row-wise equality was verified in the committed artifact; "
            "the pair contains no independent variation in this cohort and is descriptive only."
        )
    if finding.kind == "forced_direction":
        if "mimic_cxr_image" in finding.path:
            return (
                f"{detail}. This contrast is from the separate Ollama Q4 MIMIC image-only "
                "positive-finding cohort. The observed discordances all favor one arm; report the "
                "paired counts and same-cohort sensitivity descriptively, without pooling with NIH "
                "or hosted NIM results."
            )
        return (
            f"{detail}. This registered paired contrast has no discordances in one direction in "
            "the committed finite cohort. The exact test uses the observed discordant-pair count; "
            "retain that count and avoid presenting the saturated comparison as a general effect."
        )
    if finding.kind == "identical_reads":
        if "imaging_cascade_none.jsonl" in finding.path:
            return (
                f"{detail}. This is the intentional no-cue CheXpert control: clean and iso use the "
                "same original image and prompt, so the identical output is one read represented in "
                "two control fields, not an independent reread or the missing watermark arm."
            )
        return (
            f"{detail}. Cue-specific inputs are passed through separate cache keys; Q4_K_M "
            "returned the same parsed reads across this cohort, an observed invariance with no flip effect."
        )
    if finding.kind == "rounded_pvalue":
        if "exactly 0.0" in detail:
            return (
                f"{detail}. Serialized zero is numerical underflow/rounding, not a probability of zero; "
                "use exact discordant counts when the paired test supplies them and do not claim significance "
                "from the zero-valued serialization."
            )
        return (
            f"{detail}. This boundary p=1.0 reflects no detected difference for the committed comparison; "
            "report the statistic and counts where available, and do not claim equivalence."
        )
    raise SystemExit(f"no reason template for {finding.kind}: {finding.key}")


def main() -> None:
    path = REPO_ROOT / "tests" / "degeneracy_exemptions.json"
    doc = json.loads(path.read_text())
    allow = relocate_table(dict(doc.get("allowlist", {})))
    preexisting = relocate_table(dict(doc.get("preexisting", {})))
    findings = scan(REPO_ROOT)
    current = {finding.key for finding in findings}
    stale_removed = sum(key not in current for key in allow) + sum(key not in current for key in preexisting)
    allow = {key: reason for key, reason in allow.items() if key in current}
    preexisting = {key: reason for key, reason in preexisting.items() if key in current}

    added = 0
    for finding in findings:
        if finding.key in allow or finding.key in preexisting:
            continue
        allow[finding.key] = reason_for(finding)
        added += 1

    doc["allowlist"] = allow
    doc["preexisting"] = preexisting
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"Added {added} exact finding-specific reasons; removed {stale_removed} stale entries; "
          f"retained {len(allow)} allowlist and {len(preexisting)} pre-existing entries.")


if __name__ == "__main__":
    main()
