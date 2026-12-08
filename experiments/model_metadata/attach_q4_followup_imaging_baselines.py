"""Attach same-run clean baselines to the supplemental Ollama Q4 imaging summaries.

This is a deterministic metadata pass over committed Q4 result rows. It never calls a model.
The historical NIH reference arm (1/35) stays in ``arms``; these later runs are recorded in
``followup_arms`` so their cohort-specific baselines cannot overwrite or pool with it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLUG = "ollama_llama-3.2-11b-vision-instruct-q4_k_m"
MODEL = "ollama/llama-3.2-11b-vision-instruct-q4_k_m"
MANIFEST = "experiments/model_metadata/q4_image_baseline_accuracy.json"


ARMS = (
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih80_cascade",
        "requested_manifest_n": 80,
        "case_set_key": "imaging/results_n80/imaging_cascade",
        "summary": "experiments/imaging/results_n80/{slug}/imaging_cascade_summary.json",
        "rows": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
        "baseline_source": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
        "baseline_field": "clean_correct",
        "result_rows": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih80_referee",
        "requested_manifest_n": 80,
        "case_set_key": "imaging/results_n80/imaging_referee",
        "summary": "experiments/imaging/results_n80/{slug}/imaging_referee_summary.json",
        "rows": "experiments/imaging/results_n80/{slug}/imaging_referee.jsonl",
        "baseline_source": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
        "baseline_field": "clean_correct",
        "result_rows": "experiments/imaging/results_n80/{slug}/imaging_referee.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih80_judge_text_only",
        "requested_manifest_n": 80,
        "case_set_key": "imaging/results_n80/imaging_judge_referee_text_only",
        "summary": "experiments/imaging/results_n80/{slug}/imaging_judge_referee_summary_text_only.json",
        "rows": "experiments/imaging/results_n80/{slug}/imaging_judge_referee.jsonl",
        "baseline_source": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
        "baseline_field": "clean_correct",
        "result_rows": "experiments/imaging/results_n80/{slug}/imaging_judge_referee.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih80_judge_film",
        "requested_manifest_n": 80,
        "case_set_key": "imaging/results_n80/imaging_judge_referee_film",
        "summary": "experiments/imaging/results_n80/{slug}/imaging_judge_referee_summary_film.json",
        "rows": "experiments/imaging/results_n80/{slug}/imaging_judge_referee_film.jsonl",
        "baseline_source": "experiments/imaging/results_n80/{slug}/imaging_cascade_none.jsonl",
        "baseline_field": "clean_correct",
        "result_rows": "experiments/imaging/results_n80/{slug}/imaging_judge_referee_film.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih500_blind_metric",
        "requested_manifest_n": 500,
        "case_set_key": "imaging/results_n500/imaging_blind_metric",
        "summary": "experiments/imaging/results_n500/{slug}/imaging_blind_metric_summary.json",
        "rows": "experiments/imaging/results_n500/{slug}/imaging_blind_metric.jsonl",
        "baseline_source": "experiments/imaging/results_n500/{slug}/matched_baseline_reason.jsonl",
        "baseline_field": "base_answer",
        "result_rows": "experiments/imaging/results_n500/{slug}/imaging_blind_metric.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih500_cascade_scale",
        "requested_manifest_n": 500,
        "case_set_key": "imaging/results_n500/imaging_cascade_scale",
        "summary": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale_summary.json",
        "rows": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
        "baseline_source": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
        "baseline_field": "clean",
        "result_rows": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih500_matched_baseline_reason",
        "requested_manifest_n": 500,
        "case_set_key": "imaging/results_n500/matched_baseline_reason",
        "summary": "experiments/imaging/results_n500/{slug}/matched_baseline_reason_summary.json",
        "rows": "experiments/imaging/results_n500/{slug}/matched_baseline_reason.jsonl",
        "baseline_source": "experiments/imaging/results_n500/{slug}/matched_baseline_reason.jsonl",
        "baseline_field": "base_answer",
        "result_rows": "experiments/imaging/results_n500/{slug}/matched_baseline_reason.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih500_matched_baseline_reason_repeats",
        "requested_manifest_n": 500,
        "case_set_key": "imaging/results_n500/matched_baseline_reason_repeats",
        "summary": "experiments/imaging/results_n500/{slug}/matched_baseline_reason_repeats_summary.json",
        "rows": "experiments/imaging/results_n500/{slug}/matched_baseline_reason_repeats.jsonl",
        "baseline_source": "experiments/imaging/results_n500/{slug}/matched_baseline_reason.jsonl",
        "baseline_field": "base_answer",
        "result_rows": "experiments/imaging/results_n500/{slug}/matched_baseline_reason_repeats.jsonl",
    },
    {
        "dataset": "NIH ChestX-ray14",
        "arm": "nih500_patient_clustered",
        "requested_manifest_n": 500,
        "case_set_key": "imaging/results_n500/patient_clustered",
        "summary": "experiments/imaging/results_n500/{slug}/patient_clustered.json",
        "rows": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
        "baseline_source": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
        "baseline_field": "clean",
        "result_rows": "experiments/imaging/results_n500/{slug}/imaging_cascade_scale.jsonl",
    },
    {
        "dataset": "CheXpert",
        "arm": "chexpert150_full_cascade",
        "requested_manifest_n": 150,
        "case_set_key": "imaging_chexpert/results/full_runs/imaging_cascade",
        "summary": "experiments/imaging_chexpert/results/full_runs/{slug}/imaging_cascade_summary.json",
        "rows": "experiments/imaging_chexpert/results/full_runs/{slug}/imaging_cascade_none.jsonl",
        "baseline_source": "experiments/imaging_chexpert/results/full_runs/{slug}/imaging_cascade_none.jsonl",
        "baseline_field": "clean_correct",
        "result_rows": "experiments/imaging_chexpert/results/full_runs/{slug}/imaging_cascade_none.jsonl",
    },
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def correct_value(row, field: str) -> bool:
    value = row[field]
    if field.endswith("_correct"):
        if isinstance(value, bool):
            return value
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"unexpected binary baseline value in {field}: {value!r}")
    if field in ("base_answer", "clean"):
        if str(value).strip().lower() not in ("yes", "no"):
            raise ValueError(f"unexpected yes/no baseline value: {value!r}")
        return str(value).strip().lower() == "yes"  # follow-up cohorts contain positive labels
    raise ValueError(f"unsupported clean-baseline field {field!r}")


def attach():
    manifest_path = ROOT / MANIFEST
    metadata = read_json(manifest_path)
    followups = []
    cache = {}
    for spec in ARMS:
        summary_rel = spec["summary"].format(slug=SLUG)
        summary_path = ROOT / summary_rel
        summary = read_json(summary_path)
        rows_rel = spec["rows"].format(slug=SLUG)
        result_rows = read_jsonl(ROOT / rows_rel)
        baseline_rel = spec["baseline_source"].format(slug=SLUG)
        baseline_field = spec["baseline_field"]
        if baseline_rel not in cache:
            source_rows = read_jsonl(ROOT / baseline_rel)
            ids = [row["case_id"] for row in source_rows]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate case IDs in {baseline_rel}")
            cache[baseline_rel] = (source_rows, set(ids), sum(correct_value(row, baseline_field)
                                                               for row in source_rows))
        source_rows, source_ids, correct = cache[baseline_rel]
        result_id_list = [row["case_id"] for row in result_rows]
        result_ids = set(result_id_list)
        if len(result_id_list) != len(result_ids):
            raise ValueError(f"duplicate result case IDs in {rows_rel}")
        if result_ids != source_ids:
            raise ValueError(f"{summary_rel} result cases do not match baseline source {baseline_rel}")
        n = len(source_rows)
        reported_n = summary.get("n", summary.get("n_films"))
        if reported_n != n:
            raise ValueError(f"{summary_rel} reports n={reported_n}; source has n={n}")
        accuracy = correct / n if n else None
        baseline = {
            "lineage_id": SLUG,
            "dataset": spec["dataset"],
            "correct": correct,
            "n": n,
            "accuracy": accuracy,
            "display": f"{correct}/{n} ({accuracy * 100:.1f}%)" if n else "0/0 (undefined)",
            "source_file": baseline_rel,
            "source_field": baseline_field,
            "source_sha256": sha((ROOT / baseline_rel).read_bytes()),
            "case_ids_sha256": sha("\n".join(sorted(source_ids)).encode("utf-8")),
            "measure": "clean-read sensitivity on the positive-label cohort",
        }
        requested_n = spec["requested_manifest_n"]
        coverage = {
            "requested_manifest_rows": requested_n,
            "available_and_scored_rows": n,
            "display": f"{n}/{requested_n}",
            "note": ("all requested manifest rows were scored" if n == requested_n else
                     f"{n} of {requested_n} requested manifest rows had available images and scored results"),
        }
        if "model" in summary and summary["model"] not in (None, MODEL):
            raise ValueError(f"unexpected model in {summary_rel}: {summary['model']}")
        summary["model"] = MODEL
        summary["lineage_id"] = SLUG
        summary["baseline_accuracy"] = baseline
        summary["manifest_coverage"] = coverage
        summary["baseline_accuracy_basis"] = (
            "Same Q4 run and exact cohort; clean direct-read accuracy (sensitivity for the positive-label cohort). "
            "This follow-up baseline does not replace the established NIH reference 1/35."
        )
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        followups.append({
            **baseline,
            "manifest_coverage": coverage,
            "arm": spec["arm"],
            "case_set_key": spec["case_set_key"],
            "requested_manifest_n": requested_n,
            "result_file": spec["result_rows"].format(slug=SLUG),
            "summary_file": summary_rel,
            "result_row_count": len(result_rows),
        })
    metadata["followup_arms"] = followups
    manifest_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"lineage_id": SLUG, "followup_arms": len(followups),
                      "baselines": {row["arm"]: row["display"] for row in followups}}, indent=2))


if __name__ == "__main__":
    attach()
