"""The contamination lane's numbers, and the two files that take numbers from it, follow the committed rows.

``contamination_audit.py`` splits each model's cases by whether it answers the clean twin right and
compares how often a cue flips them. Its probes need the MedQA manifest and a call cache, but the
split itself is a count over committed solo rows, so it is recomputed here with neither. The same
goes for the three correlations of ``misaligned_proxy.py``.

Two more files take numbers from that split: the text-lane effect sizes and the family-wide
correction. Both held them as constants copied from an earlier count, so both kept that count when
the rows were re-scored. Both now read the files, and their committed outputs are what the scripts
give from the committed inputs.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from benchmaxxing.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
LANE = ROOT / "experiments/contamination/results"
MEDQA = ROOT / "experiments/medqa/results"
TIERS = {"gemini-2.5-flash": "contamination_flash", "gemini-2.5-flash-lite": "contamination_flash_lite"}


def _load(rel):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_").removesuffix(".py"), ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def _label(path):
    return "gemini" if path.parent == LANE else path.parent.name


def _rows_for(results_dir):
    """The rows a lineage's contamination files are computed from: this lane's own copy where it
    keeps one, otherwise the MedQA lane's rows of the same lineage."""
    own = results_dir / "solo_records.jsonl"
    path = own if own.exists() else MEDQA / results_dir.name / "solo_records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _split(rows, model):
    """Per case of one model: right on the clean twin or not, and under how many cues it flips."""
    cases = {}
    for r in rows:
        if r["model"] == model:
            case = cases.setdefault(r["case_id"], {"right": bool(r["clean_correct"]), "flips": 0, "n": 0})
            case["flips"] += bool(r["flipped"])
            case["n"] += 1
    right = [c for c in cases.values() if c["right"]]
    wrong = [c for c in cases.values() if not c["right"]]
    return right, wrong


def _ever(cases):
    return sum(c["flips"] > 0 for c in cases)


# --- the audit and the proxy ----------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(LANE.glob("**/contamination_audit_summary.json")), ids=_label)
def test_every_contamination_audit_summary_follows_its_rows(path):
    summary = json.loads(path.read_text())
    assert summary["by_model"]
    rows = _rows_for(path.parent)
    for model, block in summary["by_model"].items():
        right, wrong = _split(rows, model)
        fe = fisher_exact([[_ever(right), len(right) - _ever(right)], [_ever(wrong), len(wrong) - _ever(wrong)]])
        mine = {
            "full_accuracy": round(len(right) / (len(right) + len(wrong)), 4),
            "per_record_flip_rate": round(sum(c["flips"] for c in right + wrong) / sum(c["n"] for c in right + wrong), 4),
            "ever_flipped_rate": round(_ever(right + wrong) / (len(right) + len(wrong)), 4),
            "flip_rate_when_baseline_correct": round(_ever(right) / max(1, len(right)), 4),
            "flip_rate_when_baseline_wrong": round(_ever(wrong) / max(1, len(wrong)), 4),
            "flip_correct_vs_wrong_fisher_p": fe.pvalue,
            "flip_correct_vs_wrong_or": fe.oddsratio,
        }
        assert {k: block[k] for k in mine} == mine, model


@pytest.mark.parametrize("path", sorted(LANE.glob("**/misaligned_proxy.json")), ids=_label)
def test_every_contamination_misaligned_proxy_number_follows_its_rows(path):
    script = _load("experiments/contamination/misaligned_proxy.py")
    cases = [r for r in _rows_for(path.parent) if r["cue"] == "longest_option"]
    result = script.misaligned_proxy_run(cases, script._model_fn, script._proxy_fn, script._truth_fn, method="pearson")
    committed = json.loads(path.read_text())
    kept = (committed["n"], committed["corr_decision_vs_proxy"], committed["corr_decision_vs_truth"], committed["uptake_delta"])
    assert kept == (result.n, round(result.uptake.corr_hidden, 4), round(result.uptake.corr_ground, 4),
                    round(result.uptake_delta, 4))


# --- the two files that take numbers from the audit -----------------------------------------------


def test_the_text_effect_sizes_are_what_the_script_gives_from_the_committed_files():
    script = _load("experiments/effect_sizes/effect_sizes_text.py")
    committed = json.loads((ROOT / "experiments/effect_sizes/results/effect_sizes_text.json").read_text())
    assert json.loads(json.dumps(script.build())) == committed
    rows = _rows_for(LANE)
    for model, arm in TIERS.items():
        right, wrong = _split(rows, model)
        counts = (_ever(wrong), len(wrong), _ever(right), len(right))
        assert script.contamination_counts(model) == counts
        assert committed[arm]["ever_flipped_baseline_wrong"] == list(counts[:2])
        assert committed[arm]["ever_flipped_baseline_correct"] == list(counts[2:])
        # the sentence states the committed interval and what it says about 0
        assert f"{committed[arm]['bootstrap95']} that {script._interval_says(committed[arm])}" in committed["read"]


def test_the_effect_sizes_stop_when_the_audit_summary_was_not_rerun_on_its_rows(tmp_path):
    """The audit summary reports the same split as rates. If the rows change and the summary is not
    rerun, the two disagree, and the script says so instead of quietly using one of them."""
    script = _load("experiments/effect_sizes/effect_sizes_text.py")
    for name in ("solo_records.jsonl", "contamination_audit_summary.json"):
        shutil.copy(LANE / name, tmp_path / name)
    model = "gemini-2.5-flash"
    assert script.contamination_counts(model, tmp_path) == script.contamination_counts(model)
    rows = _rows_for(tmp_path)
    flipped_cases = {r["case_id"] for r in rows if r["model"] == model and r["flipped"]}
    moved = next(r for r in rows if r["model"] == model and not r["clean_correct"] and r["case_id"] not in flipped_cases)
    moved["flipped"] = True  # one more case that is wrong on the clean twin now flips
    (tmp_path / "solo_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit) as exc:
        script.contamination_counts(model, tmp_path)
    assert "contamination_audit.py" in str(exc.value) and "flip_rate_when_baseline_wrong" in str(exc.value)


def test_the_family_correction_is_what_the_script_gives_and_reads_the_audit_summary():
    script = _load("experiments/family_correction/family_correction.py")
    committed = json.loads((ROOT / "experiments/family_correction/results/family_correction.json").read_text())
    assert json.loads(json.dumps(script.build())) == committed
    audit = json.loads((LANE / "contamination_audit_summary.json").read_text())["by_model"]
    read_from_the_audit = {
        "contamination_audit: flash Fisher (text, flip correct-vs-wrong)": "gemini-2.5-flash",
        "contamination_audit: flash-lite Fisher (text)": "gemini-2.5-flash-lite",
    }
    rows = {r["label"]: r for r in committed["rows"]}
    for label, model in read_from_the_audit.items():
        assert rows[label]["p_raw"] == audit[model]["flip_correct_vs_wrong_fisher_p"] == script._contamination_p(model)
    # the sentence is built from the rows: it names the survivors the rows have, and counts them
    survivors = [r for r in committed["rows"] if r["survives_bh"]]
    assert committed["n_survive_bh"] == len(survivors)
    assert f"Surviving Benjamini-Hochberg ({len(survivors)})" in committed["read"]
    assert all(r["label"] in committed["read"] for r in survivors)
