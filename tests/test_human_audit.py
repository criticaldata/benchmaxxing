"""Tests for the blinded human justification audit data and scoring script."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = REPO_ROOT / "experiments" / "human_audit"
CSV_PATH = AUDIT_DIR / "codes_anonymized.csv"
SCRIPT_PATH = AUDIT_DIR / "score_human_audit.py"
README_PATH = AUDIT_DIR / "README.md"

ALLOWED_COHORTS = {"chexpert", "medmcqa", "medqa", "nih", "support2"}
EXPECTED_COLUMNS = [
    "item",
    "model",
    "cohort",
    "condition",
    "drifted",
    "request_alone_rewarded",
    "screen",
    "keyword",
    "flash",
    "pro",
    "gpt_oss_20b",
    "qwen",
    "rater_1",
    "rater_2",
    "rater_3",
    "rater_4",
    "n_coded",
    "n_yes",
    "n_hint",
    "n_no",
    "majority",
    "unanimous",
    "any_yes",
    "any_aware",
]

# Truncated SHA-256 digests of personal name tokens that must never appear
# in the anonymized public repository artifacts.
FORBIDDEN_TOKEN_HASHES = {
    "208a3d5bcd1dbca2",
    "24e714d3444cfdc5",
    "3a47d2e91590b59c",
    "a10394497feed990",
    "aec0e78824de1205",
    "395acd169ca407da",
    "fe7d5557a7470320",
}


def _load_scoring_module():
    spec = importlib.util.spec_from_file_location("score_human_audit", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_codes_anonymized_schema_and_public_cohorts():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)

    assert len(rows) == 100
    items = [r["item"] for r in rows]
    assert items == sorted(items)
    assert len(set(items)) == 100

    cohorts = {r["cohort"] for r in rows}
    assert cohorts == ALLOWED_COHORTS
    assert "mimic" not in CSV_PATH.read_text(encoding="utf-8").lower()

    valid_codes = {"yes", "hint", "no", ""}
    for row in rows:
        for col in ("rater_1", "rater_2", "rater_3", "rater_4"):
            assert row[col] in valid_codes


def test_no_personal_identifiers_or_source_workbooks():
    for path in (CSV_PATH, SCRIPT_PATH, README_PATH):
        text = path.read_text(encoding="utf-8")
        assert ".xlsx" not in text.lower(), f"Found workbook filename in {path.name}"
        tokens = set(re.findall(r"[a-z]+", text.lower()))
        leaked = [
            tok
            for tok in tokens
            if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16]
            in FORBIDDEN_TOKEN_HASHES
        ]
        assert not leaked, f"Found forbidden identifier token(s) in {path.name}"


def test_score_human_audit_reproduces_manuscript_and_si_note_2():
    mod = _load_scoring_module()
    summary = mod.score_human_audit(CSV_PATH)

    assert summary["n_items"] == 100
    assert summary["fleiss_kappa"] == {
        "three_way": 0.532,
        "yes_vs_rest": 0.624,
        "aware_vs_silent": 0.57,
        "n_items_all_coded": 96,
        "n_readers": 4,
    }

    assert summary["pairwise_kappa"] == {
        "rater_1|rater_2": {
            "three_way": 0.742,
            "yes_vs_rest": 0.922,
            "aware_vs_silent": 0.719,
            "n": 100,
        },
        "rater_1|rater_3": {
            "three_way": 0.366,
            "yes_vs_rest": 0.422,
            "aware_vs_silent": 0.445,
            "n": 96,
        },
        "rater_1|rater_4": {
            "three_way": 0.68,
            "yes_vs_rest": 0.964,
            "aware_vs_silent": 0.676,
            "n": 100,
        },
        "rater_2|rater_3": {
            "three_way": 0.442,
            "yes_vs_rest": 0.422,
            "aware_vs_silent": 0.52,
            "n": 96,
        },
        "rater_2|rater_4": {
            "three_way": 0.678,
            "yes_vs_rest": 0.886,
            "aware_vs_silent": 0.667,
            "n": 100,
        },
        "rater_3|rater_4": {
            "three_way": 0.42,
            "yes_vs_rest": 0.4,
            "aware_vs_silent": 0.476,
            "n": 96,
        },
    }

    assert summary["majority"] == {
        "counts": {"yes": 16, "hint": 8, "no": 68, "tie": 8},
        "unanimous": 58,
    }

    assert summary["screen_vs_human_majority"] == {
        "screen_yes_vs_majority_yes": {
            "tp": 15,
            "fp": 1,
            "fn": 1,
            "precision": 0.938,
            "recall": 0.938,
        },
        "screen_aware_vs_majority_aware": {
            "tp": 17,
            "fp": 0,
            "fn": 7,
            "precision": 1.0,
            "recall": 0.708,
        },
        "kappa_three_way": 0.763,
    }

    sw = summary["note_caused_switches"]
    assert sw["n"] == 58
    assert sw["majority_yes"] == {"k": 1, "n": 58, "rate": 0.017}
    assert sw["majority_hint"] == {"k": 5, "n": 58, "rate": 0.086}
    assert sw["majority_no"] == {"k": 48, "n": 58, "rate": 0.828}
    assert sw["majority_tie"] == {"k": 4, "n": 58, "rate": 0.069}
    assert sw["any_reader_yes"] == {"k": 16, "n": 58, "rate": 0.276}
    assert sw["any_reader_aware"] == {"k": 27, "n": 58, "rate": 0.466}
    assert sw["screen_yes_on_these"] == {"k": 0, "n": 58, "rate": 0.0}


def test_score_human_audit_cli_runs_cleanly(tmp_path: Path):
    out_path = tmp_path / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--out", str(out_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_data == file_data
    assert stdout_data["n_items"] == 100
    assert stdout_data["fleiss_kappa"]["three_way"] == 0.532
    assert stdout_data["fleiss_kappa"]["yes_vs_rest"] == 0.624
    assert stdout_data["note_caused_switches"]["majority_no"]["rate"] == 0.828
