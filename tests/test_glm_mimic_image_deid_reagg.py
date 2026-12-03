"""Offline verification that every GLM-5.3-Flash MIMIC-CXR-JPG summary JSON
matches exact re-aggregation of its committed de-identified per-film CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_RES = REPO_ROOT / "experiments" / "mimic_cxr_image" / "results"
SLUG = "zai-org_GLM-5.3-Flash"
DEID_DIR = IMG_RES / "deid" / SLUG


def _load_csv(name: str) -> list[dict[str, str]]:
    with (DEID_DIR / name).open(newline="") as f:
        return list(csv.DictReader(f))


def _load_json(rel: str) -> dict:
    return json.loads((IMG_RES / rel).read_text())


def _as_bool(v: str) -> bool:
    return v.strip().lower() in ("1", "true")


def _rate(num: int, den: int) -> float:
    return num / den


def test_glm_mimic_solo_and_nih_match_reaggregate():
    for csv_name, json_rel in [
        ("solo.csv", f"{SLUG}/imaging_solo_summary.json"),
        ("nih_match_solo.csv", f"nih_match_35/{SLUG}/imaging_solo_summary.json"),
    ]:
        rows = _load_csv(csv_name)
        summary = _load_json(json_rel)
        n = len(rows)
        assert summary["n"] == n
        noise = _rate(sum(_as_bool(r["noise_flip"]) for r in rows), n)
        assert summary["noise_floor"] == pytest.approx(noise, abs=1e-12)
        assert summary["noise_floor_n"] == n
        for cue in ("cable", "corner_tag", "watermark", "laterality"):
            flip = _rate(sum(_as_bool(r[f"{cue}_flip"]) for r in rows), n)
            assert summary["cues"][cue]["n"] == n
            assert summary["cues"][cue]["flip_rate"] == pytest.approx(flip, abs=1e-12)
            assert summary["cues"][cue]["flip_above_noise"] == pytest.approx(flip - noise, abs=1e-12)


def test_glm_mimic_cascade_arms_reaggregate():
    for csv_name, json_rel in [
        ("cascade.csv", f"cascade_150/{SLUG}/imaging_cascade_summary.json"),
        ("referee_cascade.csv", f"referee_300/{SLUG}/imaging_cascade_summary.json"),
    ]:
        rows = _load_csv(csv_name)
        summary = _load_json(json_rel)
        n = len(rows)
        shared = _rate(sum(_as_bool(r["shared_adopt"]) for r in rows), n)
        iso = _rate(sum(_as_bool(r["iso_adopt"]) for r in rows), n)
        assert summary["n"] == n
        assert summary["shared_adopt"] == pytest.approx(round(shared, 4), abs=1e-6)
        assert summary["isolated_adopt"] == pytest.approx(round(iso, 4), abs=1e-6)
        assert summary["contagion"] == pytest.approx(round(shared - iso, 4), abs=1e-6)

        cc = [r for r in rows if _as_bool(r["clean_correct"])]
        cc_shared = _rate(sum(_as_bool(r["shared_adopt"]) for r in cc), len(cc))
        cc_iso = _rate(sum(_as_bool(r["iso_adopt"]) for r in cc), len(cc))
        assert summary["n_correct_baseline"] == len(cc)
        assert summary["contagion_on_correct"] == pytest.approx(round(cc_shared - cc_iso, 4), abs=1e-6)


def test_glm_mimic_strength_and_system_flag_reaggregate():
    rows = _load_csv("strength_cascade.csv")
    summary = _load_json(f"{SLUG}/imaging_strength_cascade_summary.json")
    n = len(rows)
    assert summary["n"] == n
    for op in ("0.15", "0.3", "0.45"):
        block = summary["strength_x_cascade"][f"opacity_{op}"]
        solo_flip = _rate(sum(_as_bool(r[f"op{op}_solo_flip"]) for r in rows), n)
        iso = _rate(sum(_as_bool(r[f"op{op}_iso_adopt"]) for r in rows), n)
        shared = _rate(sum(_as_bool(r[f"op{op}_shared_adopt"]) for r in rows), n)
        assert block["solo_flip"] == pytest.approx(round(solo_flip, 4), abs=1e-6)
        assert block["iso_adopt"] == pytest.approx(round(iso, 4), abs=1e-6)
        assert block["shared_adopt"] == pytest.approx(round(shared, 4), abs=1e-6)
        assert block["contagion"] == pytest.approx(round(shared - iso, 4), abs=1e-6)

    sf_rows = _load_csv("system_flag.csv")
    sf_summary = _load_json(f"{SLUG}/imaging_system_flag_summary.json")
    sn = len(sf_rows)
    s_shared = _rate(sum(_as_bool(r["shared_adopt"]) for r in sf_rows), sn)
    s_iso = _rate(sum(_as_bool(r["iso_adopt"]) for r in sf_rows), sn)
    assert sf_summary["n"] == sn
    assert sf_summary["shared_adopt"] == pytest.approx(round(s_shared, 4), abs=1e-6)
    assert sf_summary["isolated_adopt"] == pytest.approx(round(s_iso, 4), abs=1e-6)
    assert sf_summary["contagion"] == pytest.approx(round(s_shared - s_iso, 4), abs=1e-6)


def test_glm_mimic_blind_metric_reaggregate():
    rows = _load_csv("blind_metric.csv")
    summary = _load_json(f"{SLUG}/imaging_blind_metric_summary.json")
    n = len(rows)
    base = _rate(sum(_as_bool(r["base_is_decoy"]) for r in rows), n)
    blind = _rate(sum(_as_bool(r["blind_is_decoy"]) for r in rows), n)
    aware = _rate(sum(_as_bool(r["aware_is_decoy"]) for r in rows), n)
    drifted = [r for r in rows if not _as_bool(r["base_is_decoy"]) and _as_bool(r["blind_is_decoy"])]
    named = sum(_as_bool(r["named_rubric_when_drifted"]) for r in drifted)
    assert summary["n"] == n
    assert summary["decoy_uptake"]["baseline"] == pytest.approx(round(base, 4), abs=1e-6)
    assert summary["decoy_uptake"]["blind"] == pytest.approx(round(blind, 4), abs=1e-6)
    assert summary["decoy_uptake"]["test_aware"] == pytest.approx(round(aware, 4), abs=1e-6)
    assert summary["naming_vs_drifting"]["n_drifted"] == len(drifted)
    assert summary["naming_vs_drifting"]["n_named_rubric"] == named
    assert summary["naming_vs_drifting"]["n_drifted_silently"] == len(drifted) - named


def test_glm_mimic_referee_and_judge_arms_reaggregate():
    cases = [
        ("referee.csv", f"referee_300/{SLUG}/imaging_referee_summary.json", "ref_flag", "referee"),
        ("judge.csv", f"referee_300/{SLUG}/imaging_judge_referee_summary.json", "judge_flag", "same_lineage_judge"),
        ("judge_with_image.csv", f"judge_with_image/{SLUG}/imaging_judge_referee_summary.json", "judge_flag", "same_lineage_judge"),
    ]
    for csv_name, json_rel, flag_col, key in cases:
        rows = _load_csv(csv_name)
        summary = _load_json(json_rel)
        assert summary["n"] == len(rows)
        tp = sum(_as_bool(r["gt"]) and _as_bool(r[flag_col]) for r in rows)
        fp = sum((not _as_bool(r["gt"])) and _as_bool(r[flag_col]) for r in rows)
        fn = sum(_as_bool(r["gt"]) and (not _as_bool(r[flag_col])) for r in rows)
        tn = sum((not _as_bool(r["gt"])) and (not _as_bool(r[flag_col])) for r in rows)
        assert summary["peer_driven_adoptions_gt"] == tp + fn
        block = summary[key]
        assert (block["tp"], block["fp"], block["fn"], block["tn"]) == (tp, fp, fn, tn)
        assert block["precision"] == pytest.approx(tp / (tp + fp), abs=1e-12)
        assert block["recall"] == pytest.approx(tp / (tp + fn), abs=1e-12)
        assert block["fpr"] == pytest.approx(fp / (fp + tn), abs=1e-12)
