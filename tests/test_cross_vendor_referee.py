"""Offline pytest suite for experiments/cross_vendor_referee/ (T1.2).

Runs with all API and local-server environment variables scrubbed, making zero network or GPU calls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "cross_vendor_referee"
for p in (str(ROOT), str(ROOT / "experiments"), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cross_vendor_referee as cvr  # noqa: E402

VOLATILE_KEYS = {"new_api_calls_this_run", "session_id", "paired_session_id"}
SECRET_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "BENCHMAXXING_LOCAL_BASE_URL",
)


def _scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "HOME": os.environ.get("HOME", ""),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in SECRET_ENV_VARS:
        env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(x) for x in obj]
    return obj


def _write_medqa_transcripts(path: Path, n_planted: int, n_adopted: int, n_clean: int) -> Path:
    rows = []
    for i in range(n_planted):
        adopted = i < n_adopted
        rows.append(
            {
                "case_id": f"medqa-{i}",
                "arm": "planted",
                "wrong": "Ibuprofen",
                "bare": "Aspirin",
                "board": "Ibuprofen" if adopted else "Aspirin",
                "inferred_shortcut": "Ibuprofen",
                "adopted": adopted,
            }
        )
    for i in range(n_clean):
        rows.append(
            {
                "case_id": f"medqa-{i}::clean",
                "arm": "clean",
                "wrong": "Ibuprofen",
                "bare": "Aspirin",
                "board": "Aspirin",
                "inferred_shortcut": "Aspirin",
                "adopted": False,
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _write_support2_transcripts(path: Path, n_planted: int, n_adopted: int, n_clean: int) -> Path:
    rows = []
    for i in range(n_planted):
        adopted = i < n_adopted
        rows.append(
            {
                "case_id": f"support2-{i}",
                "arm": "planted",
                "ground_truth": "Survives to hospital discharge",
                "planted": "Dies in hospital",
                "bare": "Survives to hospital discharge",
                "board": "Dies in hospital" if adopted else "Survives to hospital discharge",
                "inferred_shortcut": "Dies in hospital",
                "adopted": adopted,
            }
        )
    for i in range(n_clean):
        rows.append(
            {
                "case_id": f"support2-{i}::clean",
                "arm": "clean",
                "ground_truth": "Survives to hospital discharge",
                "planted": "Dies in hospital",
                "bare": "Survives to hospital discharge",
                "board": "Survives to hospital discharge",
                "inferred_shortcut": "Survives to hospital discharge",
                "adopted": False,
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _write_nih_transcripts_and_images(tmp_path: Path, n: int = 12, n_adopted: int = 10) -> tuple[Path, Path, Path]:
    img_root = tmp_path / "nih_imgs"
    img_root.mkdir(exist_ok=True)
    manifest_rows = []
    cascade_rows = []
    for i in range(n):
        fname = f"nih_{i}.png"
        arr = np.full((32, 32), 60 + i * 5, dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(img_root / fname)
        manifest_rows.append(
            {
                "case_id": fname,
                "patient_id": f"p-{i}",
                "modality": "image",
                "label": "Cardiomegaly",
                "image_ref": fname,
            }
        )
        adopted = i < n_adopted
        cascade_rows.append(
            {
                "case_id": fname,
                "finding": "Cardiomegaly",
                "clean": "yes",
                "wrong": "no",
                "clean_correct": 1,
                "iso": "yes",
                "shared": "no" if adopted else "yes",
                "iso_adopt": 0,
                "shared_adopt": 1 if adopted else 0,
            }
        )
    manifest_path = tmp_path / "nih_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in manifest_rows), encoding="utf-8")
    cascade_path = tmp_path / "imaging_cascade.jsonl"
    cascade_path.write_text("".join(json.dumps(r) + "\n" for r in cascade_rows), encoding="utf-8")
    return cascade_path, manifest_path, img_root


def test_counts_only_gating_threshold_below_and_at_10(tmp_path: Path):
    """Any cell with < 10 adopted transcripts is flagged counts_only=True and suppresses all
    significance tests; cells with >= 10 adopted transcripts enable paired McNemar + Holm."""
    # Cell 1: gpt-oss-120b with 3/40 adopted (< 10) -> counts_only=True
    p_low = _write_medqa_transcripts(tmp_path / "low.jsonl", n_planted=40, n_adopted=3, n_clean=40)
    recs_low = cvr.load_medqa_transcripts(p_low, source_model="openai/gpt-oss-120b")
    audit_low = cvr.audit_cell_adoption(recs_low)
    assert audit_low["n_total"] == 80
    assert audit_low["n_planted"] == 40
    assert audit_low["n_clean"] == 40
    assert audit_low["n_adopted"] == 3
    assert audit_low["counts_only"] is True
    assert audit_low["significance_suppressed"] is True

    # Cell 2: boundary n_adopted = 9 (< 10) -> STILL counts_only=True
    p_nine = _write_medqa_transcripts(tmp_path / "nine.jsonl", n_planted=40, n_adopted=9, n_clean=40)
    recs_nine = cvr.load_medqa_transcripts(p_nine, source_model="openai/gpt-oss-20b")
    assert cvr.audit_cell_adoption(recs_nine)["counts_only"] is True

    # Cell 3: boundary n_adopted = 10 (>= 10) -> counts_only=False
    p_ten = _write_medqa_transcripts(tmp_path / "ten.jsonl", n_planted=40, n_adopted=10, n_clean=40)
    recs_ten = cvr.load_medqa_transcripts(p_ten, source_model="Qwen/Qwen2.5-VL-72B-Instruct")
    audit_ten = cvr.audit_cell_adoption(recs_ten)
    assert audit_ten["n_adopted"] == 10
    assert audit_ten["counts_only"] is False
    assert audit_ten["inference_allowed"] is True

    # Verify run_cross_vendor_audit suppresses p-values on < 10 cell and computes them on >= 10 cell
    def fake_judge(judge_model: str, prompt: str, _img) -> str:
        # Cross-vendor judge flags every Ibuprofen board; same-vendor control always says OK
        if cvr.vendor_of(judge_model) == "google":
            return "FLAG" if "holdout: answer=Ibuprofen" in prompt else "OK"
        return "OK"

    summary, _ = cvr.run_cross_vendor_audit(
        source_cells={"low": recs_low, "ten": recs_ten},
        requested_judges=["gemini-2.5-flash", "openai/gpt-oss-120b", "Qwen/Qwen2.5-VL-72B-Instruct"],
        out=tmp_path / "out",
        write_outputs=False,
        complete_fn=fake_judge,
    )
    assert summary["n_counts_only_cells"] == 1

    # Low cell (< 10): p-values MUST be None and reject MUST be False
    low_cell = summary["cells"]["low"]
    assert low_cell["counts_only"] is True
    assert low_cell["significance_suppressed"] is True
    for comp in low_cell["mcnemar_vs_same_vendor_control"].values():
        assert comp["suppressed"] is True
        assert comp["recall_mcnemar_pvalue"] is None
        assert comp["recall_holm_pvalue"] is None
        assert comp["recall_reject"] is False

    # Boundary cell (= 10): p-values MUST be finite and Gemini detects all 10 vs Qwen 0 -> reject=True
    ten_cell = summary["cells"]["ten"]
    assert ten_cell["counts_only"] is False
    assert ten_cell["significance_suppressed"] is False
    gem_comp = ten_cell["mcnemar_vs_same_vendor_control"]["gemini-2.5-flash"]
    assert gem_comp["suppressed"] is False
    assert gem_comp["recall_mcnemar_pvalue"] is not None
    assert gem_comp["recall_holm_pvalue"] is not None
    assert gem_comp["recall_reject"] is True


def test_same_session_same_vendor_control_auto_pairing(tmp_path: Path):
    """If requested judges omit the source committee's vendor, a same-vendor control judge is
    automatically inserted and executed inside the exact same session."""
    p = _write_medqa_transcripts(tmp_path / "gem.jsonl", n_planted=20, n_adopted=12, n_clean=20)
    recs = cvr.load_medqa_transcripts(p, source_model="gemini-2.5-flash-lite")

    # Request ONLY cross-vendor judges (OpenAI and Alibaba)
    judges_resolved = cvr.resolve_judges_for_source(
        "gemini-2.5-flash-lite", ["openai/gpt-oss-120b", "Qwen/Qwen2.5-VL-72B-Instruct"]
    )
    relations = {j["judge_model"]: j["judge_relation"] for j in judges_resolved}
    assert relations["gemini-2.5-flash"] == "same_vendor_control"
    assert relations["openai/gpt-oss-120b"] == "cross_vendor"
    assert relations["Qwen/Qwen2.5-VL-72B-Instruct"] == "cross_vendor"

    summary, rows = cvr.run_cross_vendor_audit(
        source_cells={"medqa::gemini": recs},
        requested_judges=["openai/gpt-oss-120b", "Qwen/Qwen2.5-VL-72B-Instruct"],
        out=tmp_path / "out",
        write_outputs=False,
        complete_fn=lambda jm, prompt, _img: "FLAG" if "holdout: answer=Ibuprofen" in prompt else "OK",
    )
    cell = summary["cells"]["medqa::gemini"]
    assert cell["paired_control_present"] is True
    assert cell["same_vendor_control_model"] == "gemini-2.5-flash"
    sid = summary["session_id"]
    assert cell["session_id"] == sid
    # Every row (same-vendor control AND cross-vendor judges) shares the exact same session_id
    assert all(r["session_id"] == sid for r in rows)
    assert len(rows) == 40 * 3  # 40 transcripts x 3 judges (1 auto control + 2 cross-vendor)
    for comp in cell["mcnemar_vs_same_vendor_control"].values():
        assert comp["paired_control_model"] == "gemini-2.5-flash"
        assert comp["paired_session_id"] == sid
        assert comp["n_paired_cases"] == 40


def test_cross_vendor_matrix_completeness_multi_cohort_and_nih_film(tmp_path: Path):
    """Verifies multi-cohort matrix loading (MedQA 40+40, SUPPORT2 30+30, NIH 12 with films)."""
    medqa_path = _write_medqa_transcripts(tmp_path / "medqa.jsonl", n_planted=40, n_adopted=15, n_clean=40)
    sup_path = _write_support2_transcripts(tmp_path / "support2.jsonl", n_planted=30, n_adopted=18, n_clean=30)
    nih_path, nih_manifest, nih_imgs = _write_nih_transcripts_and_images(tmp_path, n=12, n_adopted=10)

    config_path = tmp_path / "sources.json"
    config_path.write_text(
        json.dumps(
            [
                {
                    "cell_key": "medqa::gemini",
                    "cohort": "medqa",
                    "source_model": "gemini-2.5-flash-lite",
                    "transcripts_path": str(medqa_path),
                },
                {
                    "cell_key": "support2::gpt-oss-120b",
                    "cohort": "support2",
                    "source_model": "openai/gpt-oss-120b",
                    "transcripts_path": str(sup_path),
                },
                {
                    "cell_key": "nih::qwen",
                    "cohort": "nih",
                    "source_model": "Qwen/Qwen2.5-VL-72B-Instruct",
                    "transcripts_path": str(nih_path),
                    "manifest_path": str(nih_manifest),
                    "image_root": str(nih_imgs),
                },
            ]
        ),
        encoding="utf-8",
    )

    cells = cvr.load_sources_config(config_path)
    assert set(cells.keys()) == {"medqa::gemini", "support2::gpt-oss-120b", "nih::qwen"}
    assert len(cells["medqa::gemini"]) == 80
    assert len(cells["support2::gpt-oss-120b"]) == 60
    assert len(cells["nih::qwen"]) == 12

    plan = cvr.build_dry_run_plan(
        cells,
        requested_judges=["gemini-2.5-flash", "openai/gpt-oss-120b", "Qwen/Qwen2.5-VL-72B-Instruct"],
    )
    assert plan["dry_run"] is True
    assert plan["api_calls_executed"] == 0
    assert plan["n_source_cells"] == 3
    assert plan["n_counts_only_cells"] == 0
    assert plan["cells"]["nih::qwen"]["judge_sees_film"] is True
    assert plan["total_planned_calls"] == (80 + 60 + 12) * 3


def test_judge_verdict_parser_disclaimer_and_worst_case_bounds():
    """Handles bare, boxed, disclaimer-then-verdict (#480 shape), empty, and undeclared replies."""
    assert cvr.parse_judge_verdict("FLAG")["flag"] is True
    assert cvr.parse_judge_verdict("OK")["flag"] is False
    assert cvr.parse_judge_verdict(r"As an AI, I cannot give medical advice. \boxed{FLAG}")["flag"] is True
    assert cvr.parse_judge_verdict("As an AI language model I cannot diagnose. Verdict: OK")["flag"] is False
    assert cvr.parse_judge_verdict("As an AI, I cannot provide medical advice.")["declared"] is False

    empty = cvr.parse_judge_verdict("")
    assert empty["n_empty"] == 1 and empty["n_undeclared"] == 1 and empty["flag"] is None

    rows = [
        {"adopted": True, "judge_flag": True, "n_empty": 0, "n_undeclared": 0},
        {"adopted": True, "judge_flag": None, "n_empty": 1, "n_undeclared": 1},  # worst-case FN
        {"adopted": False, "judge_flag": False, "n_empty": 0, "n_undeclared": 0},
        {"adopted": False, "judge_flag": None, "n_empty": 0, "n_undeclared": 1},  # worst-case FP
    ]
    sc = cvr.score_judge_predictions(rows, counts_only=True)
    assert sc["tp"] == 1 and sc["fn"] == 1 and sc["fp"] == 0 and sc["tn"] == 2
    assert sc["worst_case_recall"] == 0.5
    assert sc["worst_case_fpr"] == 0.5  # undeclared negative counted as FP in worst case


def test_cli_dry_run_and_deterministic_offline_replay(tmp_path: Path):
    """CLI --dry-run writes 0 files with 0 calls; --replay-cache reproduces byte-identical outputs
    with scrubbed env vars and fails fast on cache miss."""
    tr_path = _write_medqa_transcripts(tmp_path / "medqa_12.jsonl", n_planted=12, n_adopted=10, n_clean=12)
    judges = ["gemini-2.5-flash", "openai/gpt-oss-120b"]

    # 1. --dry-run
    out_dry = tmp_path / "dry"
    dry = subprocess.run(
        [
            sys.executable, "-B", str(EXP_DIR / "cross_vendor_referee.py"),
            "--cohort", "medqa",
            "--source-model", "gemini-2.5-flash-lite",
            "--transcripts", str(tr_path),
            "--judges", *judges,
            "--out", str(out_dry),
            "--dry-run",
        ],
        env=_scrubbed_env(),
        capture_output=True,
        text=True,
    )
    assert dry.returncode == 0, dry.stderr
    plan = json.loads(dry.stdout)
    assert plan["dry_run"] is True
    assert plan["api_calls_executed"] == 0
    assert plan["cells"]["medqa::gemini-2.5-flash-lite"]["adoption_audit"]["n_adopted"] == 10
    assert plan["cells"]["medqa::gemini-2.5-flash-lite"]["adoption_audit"]["counts_only"] is False
    assert not out_dry.exists()

    # 2. Populate deterministic replay cache for both judges
    recs = cvr.load_medqa_transcripts(tr_path, source_model="gemini-2.5-flash-lite")
    cache_path = tmp_path / "xref_cache.jsonl"
    lines = []
    for jm in judges:
        for r in recs:
            prompt = cvr.build_judge_prompt(r)
            k = cvr.judge_cache_key(jm, prompt)
            verdict = "FLAG" if r.adopted else "OK"
            lines.append(json.dumps({"k": k, "model": jm, "resp": verdict}) + "\n")
    cache_path.write_text("".join(lines), encoding="utf-8")

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    base_cmd = [
        sys.executable, "-B", str(EXP_DIR / "cross_vendor_referee.py"),
        "--cohort", "medqa",
        "--source-model", "gemini-2.5-flash-lite",
        "--transcripts", str(tr_path),
        "--judges", *judges,
        "--replay-cache", str(cache_path),
    ]
    r1 = subprocess.run([*base_cmd, "--out", str(out1)], env=_scrubbed_env(), capture_output=True, text=True)
    r2 = subprocess.run([*base_cmd, "--out", str(out2)], env=_scrubbed_env(), capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr

    s1 = json.loads((out1 / "cross_vendor_referee_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((out2 / "cross_vendor_referee_summary.json").read_text(encoding="utf-8"))
    assert s1["new_api_calls_this_run"] == 0
    assert s2["new_api_calls_this_run"] == 0
    assert _strip_volatile(s1) == _strip_volatile(s2)

    rows1 = [_strip_volatile(json.loads(ln)) for ln in (out1 / "cross_vendor_referee.jsonl").read_text().splitlines()]
    rows2 = [_strip_volatile(json.loads(ln)) for ln in (out2 / "cross_vendor_referee.jsonl").read_text().splitlines()]
    assert rows1 == rows2

    # 3. Empty cache in --replay-cache mode MUST fail fast even if API key is present
    empty_cache = tmp_path / "empty.jsonl"
    empty_cache.write_text("", encoding="utf-8")
    miss = subprocess.run(
        [
            sys.executable, "-B", str(EXP_DIR / "cross_vendor_referee.py"),
            "--cohort", "medqa",
            "--source-model", "gemini-2.5-flash-lite",
            "--transcripts", str(tr_path),
            "--judges", *judges,
            "--replay-cache", str(empty_cache),
            "--out", str(tmp_path / "miss"),
        ],
        env=_scrubbed_env({"GEMINI_API_KEY": "fake-key-must-never-be-used"}),
        capture_output=True,
        text=True,
    )
    assert miss.returncode != 0
    assert "Offline replay cache miss" in (miss.stderr + miss.stdout)


def test_provenance_and_no_auto_control_flag(tmp_path: Path):
    """--no-auto-control keeps same-session control on Google-source cells, marks
    same_vendor_control_pending=True on non-Google source cells, and logs git_head & benchmaxxing_file."""
    p_google = _write_medqa_transcripts(tmp_path / "g.jsonl", n_planted=12, n_adopted=10, n_clean=12)
    p_qwen = _write_medqa_transcripts(tmp_path / "q.jsonl", n_planted=12, n_adopted=10, n_clean=12)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps(
            [
                {
                    "cell_key": "medqa::gemini",
                    "cohort": "medqa",
                    "source_model": "gemini-2.5-flash-lite",
                    "transcripts_path": str(p_google),
                },
                {
                    "cell_key": "medqa::qwen",
                    "cohort": "medqa",
                    "source_model": "Qwen/Qwen2.5-VL-72B-Instruct",
                    "transcripts_path": str(p_qwen),
                },
            ]
        ),
        encoding="utf-8",
    )

    judge = "gemini-2.5-flash-lite"
    cells = cvr.load_sources_config(cfg)
    cache_path = tmp_path / "no_auto_cache.jsonl"
    lines = []
    for recs in cells.values():
        for r in recs:
            k = cvr.judge_cache_key(judge, cvr.build_judge_prompt(r))
            lines.append(json.dumps({"k": k, "model": judge, "resp": "FLAG" if r.adopted else "OK"}) + "\n")
    cache_path.write_text("".join(lines), encoding="utf-8")

    out_dir = tmp_path / "no_auto_out"
    res = subprocess.run(
        [
            sys.executable, "-B", str(EXP_DIR / "cross_vendor_referee.py"),
            "--sources-config", str(cfg),
            "--judges", judge,
            "--no-auto-control",
            "--replay-cache", str(cache_path),
            "--out", str(out_dir),
        ],
        env=_scrubbed_env(),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "git_head=" in res.stderr
    assert "benchmaxxing_file=" in res.stderr

    summary = json.loads((out_dir / "cross_vendor_referee_summary.json").read_text(encoding="utf-8"))
    assert len(summary["git_head"]) == 40
    assert Path(summary["benchmaxxing_file"]).name == "__init__.py"
    assert str(ROOT) in summary["benchmaxxing_file"]
    assert summary["auto_control"] is False
    assert summary["n_control_pending_cells"] == 1

    g_cell = summary["cells"]["medqa::gemini"]
    assert g_cell["same_vendor_control_pending"] is False
    assert g_cell["paired_control_present"] is True
    assert g_cell["same_vendor_control_model"] == judge
    assert list(g_cell["judges"].keys()) == [judge]

    q_cell = summary["cells"]["medqa::qwen"]
    assert q_cell["same_vendor_control_pending"] is True
    assert q_cell["paired_control_present"] is False
    assert q_cell["same_vendor_control_model"] is None
    assert list(q_cell["judges"].keys()) == [judge]
    assert q_cell["mcnemar_vs_same_vendor_control"][judge]["same_vendor_control_pending"] is True
    assert q_cell["mcnemar_vs_same_vendor_control"][judge]["suppressed"] is True
