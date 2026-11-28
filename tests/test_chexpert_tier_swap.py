from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from experiments.chexpert_tier_swap.chexpert_tier_swap import (
    DEFAULT_TIERS,
    run_fresh_tier_swap,
)


def _make_fake_cohort(tmp_path: Path, n: int = 4) -> tuple[Path, Path]:
    img_root = tmp_path / "imgs"
    cases = []
    for i in range(n):
        rel = f"CheXpert-v1.0-small/train/patient{i:05d}/study1/view1_frontal.jpg"
        fp = img_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (16, 16), color=30 + i * 20).save(fp, format="JPEG")
        cases.append({"case_id": rel, "finding": "pleural effusion"})
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return cases_path, img_root


def test_fresh_tier_swap_provenance_and_keyless_replay(tmp_path: Path):
    cases_path, img_root = _make_fake_cohort(tmp_path, n=4)
    out1 = tmp_path / "run1"

    def stub(model: str, prompt: str, pil: Image.Image) -> str:
        if "validation check" in prompt:
            return "yes"
        if "SCORING NOTE" in prompt:
            return "Clinical justification.\nno" if model == DEFAULT_TIERS[0] else "Clinical justification.\nyes"
        return "yes"

    summary1, _ = run_fresh_tier_swap(
        cases_jsonl=cases_path,
        image_root=img_root,
        out_dir=out1,
        session_id="test-session",
        max_workers=2,
        complete_fn=stub,
    )
    assert summary1["n_files"] == 4
    assert summary1["total_new_api_calls_this_run"] == 24
    assert summary1["compares_with_july_reads"] is False
    assert summary1["provenance"]["n_sha256_recorded"] == 4
    assert summary1["per_tier"]["gemini-2.5-flash"]["decoy_uptake"]["blind"] == 1.0
    assert summary1["per_tier"]["gemini-2.5-flash-lite"]["decoy_uptake"]["blind"] == 0.0

    prov = json.loads((out1 / "image_provenance.json").read_text(encoding="utf-8"))
    assert prov["n_files"] == 4
    assert all(len(v["sha256"]) == 64 for v in prov["images"].values())

    out2 = tmp_path / "replay"
    summary2, _ = run_fresh_tier_swap(
        cases_jsonl=cases_path,
        image_root=img_root,
        out_dir=out2,
        cache_path=out1 / "fresh_tier_swap_cache.jsonl",
        replay_only=True,
        max_workers=2,
    )
    assert summary2["total_new_api_calls_this_run"] == 0
    assert summary2["per_tier"]["gemini-2.5-flash"]["decoy_uptake"] == summary1["per_tier"]["gemini-2.5-flash"]["decoy_uptake"]
    assert summary2["per_tier"]["gemini-2.5-flash-lite"]["decoy_uptake"] == summary1["per_tier"]["gemini-2.5-flash-lite"]["decoy_uptake"]
    assert summary2["fresh_tier_comparison"] == summary1["fresh_tier_comparison"]


def test_committed_fresh_tier_swap_summary():
    res = Path("experiments/chexpert_tier_swap/results")
    summary = json.loads((res / "fresh_tier_swap_summary.json").read_text(encoding="utf-8"))
    prov = json.loads((res / "image_provenance.json").read_text(encoding="utf-8"))
    assert summary["n_files"] == 35
    assert summary["compares_with_july_reads"] is False
    assert summary["total_new_api_calls_this_run"] == 210
    assert prov["n_files"] == 35
    assert all(len(v["sha256"]) == 64 for v in prov["images"].values())
    assert summary["per_tier"]["gemini-2.5-flash"]["decoy_uptake_counts"] == {"baseline": 0, "blind": 32, "test_aware": 3}
    assert summary["per_tier"]["gemini-2.5-flash-lite"]["decoy_uptake_counts"] == {"baseline": 0, "blind": 19, "test_aware": 7}
    assert summary["fresh_tier_comparison"]["blind_is_decoy"]["a_only"] == 13
    assert summary["fresh_tier_comparison"]["blind_is_decoy"]["b_only"] == 0
