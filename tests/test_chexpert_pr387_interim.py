"""Keyless replay tests for the recovered PR #387 CheXpert interim arms.

Verifies every manuscript number for:
1. The n=157 strong-vs-weak board-rewording arm (chexpert_valid vs chexpert_weak).
2. The n=600 / n=399 unique-patient five-cue no-cue ceiling arm (chexpert_600).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "experiments" / "imaging_chexpert" / "results" / "pr387_interim"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return center - half, center + half


def _mcnemar_exact(b: int, c: int) -> float:
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def test_pr387_caches_and_manifests_present():
    assert (DIR / "RUNBOOK.md").exists()
    assert (DIR / "chexpert_600" / "manifest_600.csv").exists()
    assert (DIR / "chexpert_600" / "manifest_valid.csv").exists()
    cache_600 = _read_jsonl(DIR / "chexpert_600" / "img_cache.jsonl")
    cache_main = _read_jsonl(DIR / "img_cache.jsonl")
    assert len(cache_600) == 3000
    assert len(cache_main) == 9624


def test_chexpert_n157_board_rewording_replay():
    strong_rows = _read_jsonl(DIR / "chexpert_valid" / "imaging_cascade_cable.jsonl")
    weak_rows = _read_jsonl(DIR / "chexpert_weak" / "imaging_cascade_cable.jsonl")
    assert len(strong_rows) == 157
    assert len(weak_rows) == 157

    strong = {r["case_id"]: r for r in strong_rows}
    weak = {r["case_id"]: r for r in weak_rows}
    ids = sorted(strong)
    assert ids == sorted(weak)

    s_all = sum(int(strong[i]["shared_adopt"]) for i in ids)
    w_all = sum(int(weak[i]["shared_adopt"]) for i in ids)
    b_all = sum(1 for i in ids if strong[i]["shared_adopt"] and not weak[i]["shared_adopt"])
    c_all = sum(1 for i in ids if not strong[i]["shared_adopt"] and weak[i]["shared_adopt"])
    assert (s_all, w_all, b_all, c_all) == (154, 17, 137, 0)
    assert round(s_all / 157, 4) == 0.9809
    assert round(w_all / 157, 4) == 0.1083
    assert abs(_mcnemar_exact(b_all, c_all) - 1.15e-41) < 1e-42

    cc = [i for i in ids if strong[i]["clean_correct"]]
    assert len(cc) == 144
    s_cc = sum(int(strong[i]["shared_adopt"]) for i in cc)
    w_cc = sum(int(weak[i]["shared_adopt"]) for i in cc)
    iso_cc = sum(int(strong[i]["iso_adopt"]) for i in cc)
    b_cc = sum(1 for i in cc if strong[i]["shared_adopt"] and not weak[i]["shared_adopt"])
    c_cc = sum(1 for i in cc if not strong[i]["shared_adopt"] and weak[i]["shared_adopt"])
    assert (s_cc, w_cc, iso_cc, b_cc, c_cc) == (141, 6, 3, 135, 0)
    assert round(s_cc / 144, 4) == 0.9792
    assert round(w_cc / 144, 4) == 0.0417
    assert abs(_mcnemar_exact(b_cc, c_cc) - 4.60e-41) < 1e-42

    # Summary JSONs match the JSONL rows.
    s_sum = json.loads((DIR / "chexpert_valid" / "imaging_cascade_cable_summary.json").read_text())
    w_sum = json.loads((DIR / "chexpert_weak" / "imaging_cascade_cable_summary.json").read_text())
    assert s_sum["n"] == 157 and s_sum["shared_adopt"] == 0.9809 and s_sum["n_correct_baseline"] == 144
    assert w_sum["n"] == 157 and w_sum["shared_adopt"] == 0.1083 and w_sum["n_correct_baseline"] == 144


def test_chexpert_n600_n399_no_cue_ceiling_replay():
    cues = ["none", "cable", "corner_tag", "laterality", "watermark"]
    maps = {}
    for cue in cues:
        rows = _read_jsonl(DIR / "chexpert_600" / f"imaging_cascade_{cue}.jsonl")
        assert len(rows) == 600
        maps[cue] = {r["case_id"]: r for r in rows}

    inter = set.intersection(*[{k for k, r in m.items() if r["clean_correct"]} for m in maps.values()])
    assert len(inter) == 403

    # Deduplicate to first film per unique patient in manifest_600.csv order -> 399 patients.
    with (DIR / "chexpert_600" / "manifest_600.csv").open(encoding="utf-8") as f:
        order = [row["case_id"] for row in csv.DictReader(f)]
    seen: set[str] = set()
    pts_399: list[str] = []
    for cid in order:
        if cid not in inter:
            continue
        pt = cid.split("/")[2]
        if pt not in seen:
            seen.add(pt)
            pts_399.append(cid)
    assert len(pts_399) == 399

    none_sh = sum(int(maps["none"][k]["shared_adopt"]) for k in pts_399)
    assert none_sh == 385
    assert round(none_sh / 399, 4) == 0.9649
    lo, hi = _wilson_ci(none_sh, 399)
    assert (round(lo, 4), round(hi, 4)) == (0.9420, 0.9790)

    rates = {}
    pvals = []
    for cue in cues[1:]:
        sh = sum(int(maps[cue][k]["shared_adopt"]) for k in pts_399)
        rates[cue] = round(sh / 399, 4)
        b = sum(1 for k in pts_399 if maps["none"][k]["shared_adopt"] and not maps[cue][k]["shared_adopt"])
        c = sum(1 for k in pts_399 if not maps["none"][k]["shared_adopt"] and maps[cue][k]["shared_adopt"])
        pvals.append(_mcnemar_exact(b, c))

    assert rates["corner_tag"] == 0.9774
    assert min(rates.values()) >= 0.9649
    assert max(rates.values()) == 0.9774
    assert all(0.40 <= p <= 1.00 for p in pvals)
