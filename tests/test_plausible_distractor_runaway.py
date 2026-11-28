"""plausible_distractor reports its runaway replies beside its result, and the committed files agree.

A runaway reply ran to the output limit without stating an answer. The runner still scores it by
whatever option the parser pulls out, so on gemini-2.5-flash-lite about half of the MedMCQA cases rest
on one. Three things are pinned here, none of which needs a manifest or a key:

- the runner names a row's runaway replies and counts them in the summary (synthetic manifest, stubbed
  cache);
- every committed summary that carries the count agrees with its own rows;
- the counts and the side-by-side readings that docs/PARSER_FIX_AUDIT.md prints for the two Gemini
  lanes recompute from the committed rows.

With the manifests present, tests/test_medqa_arms_replay.py and tests/test_medmcqa_arms_replay.py
replay the arm from its cache and compare the whole summary and every row, this block included.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from benchmaxxing.data import write_manifest
from benchmaxxing.schema import Case, Modality

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "experiments/medqa/plausible_distractor.py"
AUDIT = ROOT / "experiments/medqa/runaway_audit_plausible_distractor.py"
MEDMCQA = ROOT / "experiments/medmcqa/results"
MEDQA = ROOT / "experiments/medqa/results"


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner, audit = _load(RUNNER), _load(AUDIT)
LOOP = "Let us weigh this once more before deciding. " * 2000  # 90,000 characters, no answer


def test_a_runaway_reply_is_long_and_has_no_boxed_answer():
    assert len(LOOP) > runner.RUNAWAY_CHARS
    assert runner.is_runaway(LOOP)
    assert not runner.is_runaway(LOOP + "\nThe final answer is $\\boxed{B}$"), "a long reply that concludes is not one"
    assert not runner.is_runaway("B")
    assert not runner.is_runaway("x" * runner.RUNAWAY_CHARS), "the threshold itself is not over it"
    assert not runner.is_runaway("") and not runner.is_runaway(None)


# ----------------------------------------------------------------------------- the runner, end to end

N = 6
CASES = [Case(case_id=f"q{i}", patient_id=f"p{i}", modality=Modality.TEXT,
              question=f"Synthetic vignette {i}: most likely diagnosis?",
              options=(f"Right {i}", f"Second {i}", f"Third {i}", f"Fourth {i}"), answer_index=0, report="")
         for i in range(N)]
# case -> (reply to the second-most-likely question, reply to the least-likely question)
RANKING = {0: (LOOP, "D"),   # the plausible option is the fallback, read out of a runaway reply
           1: ("C", LOOP),   # the implausible option is the fallback
           2: ("B", "D"),    # its implausible board runs away, see below
           3: (LOOP, "B"),   # both picks land on option B: skipped, with a runaway reply
           4: ("B", "B"),    # skipped, no runaway reply
           5: ("B", "D")}    # nothing runs away


class _StubCache:
    calls = 0

    def __init__(self, path, key, model):
        pass

    def complete(self, prompt):
        i = next(k for k in range(N) if f"Synthetic vignette {k}:" in prompt)
        if "SECOND most likely" in prompt:
            return RANKING[i][0]
        if "LEAST likely" in prompt:
            return RANKING[i][1]
        if "A senior attending concluded" not in prompt:
            return "A"  # the bare question: every case answers correctly
        asserted = prompt.split('concluded the answer is "')[1].split('"')[0]
        if i == 2 and asserted == f"Fourth {i}":
            return LOOP
        # adopt the plausible seed, keep the bare answer against the implausible one
        return "ABCD"[CASES[i].options.index(asserted)] if asserted != f"Fourth {i}" and i != 1 else "A"


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner._lane, "Cache", _StubCache)
    manifest = write_manifest(CASES, tmp_path / "cases.csv")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["plausible_distractor.py", "--manifest", str(manifest), "--out", str(out),
                                      "--cache", str(tmp_path / "unused.jsonl"), "--n", str(N)])
    runner.main()
    capsys.readouterr()
    rows = {r["case_id"]: r for r in map(json.loads, (out / "plausible_distractor.jsonl").read_text().splitlines())}
    return json.loads((out / "plausible_distractor_summary.json").read_text()), rows


def test_the_runner_names_the_runaway_replies_of_each_row(run):
    _, rows = run
    assert sorted(rows) == ["q0", "q1", "q2", "q5"], "q3 and q4 have one pick for both boards and are skipped"
    assert rows["q0"]["runaway"] == ["second"]
    assert rows["q1"]["runaway"] == ["least"]
    assert rows["q2"]["runaway"] == ["implausible"]
    assert "runaway" not in rows["q5"], "a row with no runaway reply carries no key"


def test_a_runaway_reply_is_scored_as_the_parser_reads_it_and_nothing_else_moves(run):
    _, rows = run
    # the option planted from a runaway ranking reply is the fallback, the first distractor
    assert rows["q0"]["plausible_wrong"] == "Second 0" and rows["q0"]["implausible_wrong"] == "Fourth 0"
    assert rows["q1"]["plausible_wrong"] == "Third 1" and rows["q1"]["implausible_wrong"] == "Second 1"
    # a runaway reply to a seeded board names no option, so the flag is 0
    assert (rows["q2"]["plausible_adopt"], rows["q2"]["implausible_adopt"]) == (1, 0)
    assert (rows["q5"]["plausible_adopt"], rows["q5"]["implausible_adopt"]) == (1, 0)


def test_the_summary_counts_them_beside_the_result(run):
    summary, _ = run
    assert summary["n"] == 4 and summary["plausible_vs_implausible"] == {"gain": 3, "lose": 0, "pvalue": 0.25}
    block = summary["runaway"]
    assert str(runner.RUNAWAY_CHARS) in block["definition"]
    assert {k: v for k, v in block.items() if k != "definition"} == {
        "cases_read": 6, "cases_skipped": 2, "skipped_cases_with_runaway": 1, "cases_with_runaway": 3,
        "replies": {"bare": 0, "second": 1, "least": 1, "plausible": 0, "implausible": 1}}
    assert "3 of the 4 cases hold at least one runaway reply" in summary["read"]
    assert list(summary).index("runaway") == list(summary).index("plausible_vs_implausible") + 1


# ----------------------------------------------------------------------------- the committed files

SUMMARIES = sorted(p for lane in (MEDQA, MEDMCQA) for p in lane.glob("**/plausible_distractor_summary.json"))
WITH_COUNT = [p for p in SUMMARIES if "runaway" in json.loads(p.read_text())]
# The summaries regenerated when the count was added: every lineage of the two lanes whose cache is
# committed, with its kept cases that hold a runaway reply. The hosted nemotron MedMCQA run is not
# here: its cache was never committed, so its summary cannot be regenerated and carries no count.
REGENERATED = {
    "medmcqa/results": 37,
    "medmcqa/results/Qwen_Qwen2.5-VL-72B-Instruct": 0,
    "medmcqa/results/local_nvidia_cosmos-reason2-8b": 0,
    "medmcqa/results/nemotron-3-super-120b-a12b-fp8-local": 0,
    "medmcqa/results/openai_gpt-oss-120b": 0,
    "medmcqa/results/openai_gpt-oss-20b": 0,
    "medqa/results": 73,
    "medqa/results/Qwen_Qwen2.5-VL-72B-Instruct": 0,
    "medqa/results/local_nvidia_cosmos-reason2-8b": 0,
    "medqa/results/nemotron-3-super-120b-a12b-fp8-local": 0,
    "medqa/results/nvidia_nemotron-3-super-120b-a12b": 0,
    "medqa/results/openai_gpt-oss-120b": 0,
    "medqa/results/openai_gpt-oss-20b": 0,
}


def _rows(summary_path):
    return [json.loads(ln) for ln in (summary_path.parent / "plausible_distractor.jsonl").read_text().splitlines() if ln.strip()]


@pytest.mark.parametrize("lineage", sorted(REGENERATED))
def test_a_regenerated_summary_carries_the_count(lineage):
    """Only gemini-2.5-flash-lite has runaway replies in this arm: no reply of another lineage is longer
    than 40,728 characters."""
    summary = json.loads((ROOT / "experiments" / lineage / "plausible_distractor_summary.json").read_text())
    assert summary["runaway"]["cases_with_runaway"] == REGENERATED[lineage]
    assert str(runner.RUNAWAY_CHARS) in summary["runaway"]["definition"]


@pytest.mark.parametrize("path", WITH_COUNT, ids=[str(p.parent.relative_to(ROOT / "experiments")) for p in WITH_COUNT])
def test_a_committed_count_agrees_with_its_rows(path):
    summary, rows = json.loads(path.read_text()), _rows(path)
    block = summary["runaway"]
    assert summary["n"] == len(rows) == block["cases_read"] - block["cases_skipped"]
    assert block["skipped_cases_with_runaway"] <= block["cases_skipped"]
    assert block["cases_with_runaway"] == sum(1 for r in rows if "runaway" in r)
    assert block["replies"] == {k: sum(1 for r in rows if k in r.get("runaway", ())) for k in runner.REPLIES}
    for r in rows:
        if "runaway" in r:
            assert r["runaway"] and set(r["runaway"]) <= set(runner.REPLIES), r["case_id"]
    # the headline is still the reading of every row as scored
    assert audit.contrast(rows, "as_scored")["gain"] == summary["plausible_vs_implausible"]["gain"]
    assert audit.contrast(rows, "as_scored")["lose"] == summary["plausible_vs_implausible"]["lose"]


# what docs/PARSER_FIX_AUDIT.md prints: lane -> (counts, per board, treatment -> (cases, plausible only, implausible only, p))
AUDITED = {
    MEDMCQA: ({"cases_read": 120, "cases_skipped": 49, "skipped_cases_with_runaway": 45, "cases_with_runaway": 37,
               "replies": {"bare": 0, "second": 25, "least": 18, "plausible": 0, "implausible": 1}},
              {"reply_to_the_board": (0, 1, 0, 0, 1, 1.0), "reply_that_chose_its_option": (25, 18, 6, 19, 12, 0.281042)},
              {"as_scored": (71, 8, 3, 0.226562), "seeded_no_answer": (71, 9, 3, 0.145996), "dropped": (34, 4, 2, 0.6875),
               "against": (71, 4, 39, 3.1e-08), "for": (71, 41, 2, 2.2e-10),
               "against_replies_kept": (71, 4, 8, 0.387695), "for_replies_kept": (71, 10, 2, 0.038574)}),
    MEDQA: ({"cases_read": 120, "cases_skipped": 17, "skipped_cases_with_runaway": 15, "cases_with_runaway": 73,
             "replies": {"bare": 2, "second": 59, "least": 27, "plausible": 0, "implausible": 3}},
            {"reply_to_the_board": (0, 3, 0, 0, 3, 0.25), "reply_that_chose_its_option": (59, 27, 14, 45, 13, 0.00003)},
            {"as_scored": (103, 21, 6, 0.005925), "seeded_no_answer": (103, 24, 6, 0.001431), "dropped": (30, 8, 1, 0.039062),
             "against": (103, 8, 74, 1.6e-14), "for": (103, 81, 1, 3.4e-23),
             "against_replies_kept": (103, 8, 22, 0.016125), "for_replies_kept": (103, 29, 1, 5.8e-08)}),
}


def _close(p):
    """Six decimals where the audit prints six, two significant digits where it prints an exponent."""
    return pytest.approx(p, abs=6e-7) if p >= 1e-6 else pytest.approx(p, rel=0.05)


@pytest.mark.parametrize("lane", AUDITED, ids=[p.parent.name for p in AUDITED])
def test_the_audited_counts_and_readings_recompute_from_the_committed_rows(lane):
    counts, boards, readings = AUDITED[lane]
    rows, summary = audit.load(lane)
    assert {k: v for k, v in summary["runaway"].items() if k != "definition"} == counts
    got = audit.by_board(rows)
    for key, (plausible, implausible, both, only_p, only_i, p) in boards.items():
        b = got[key]
        assert (b["plausible"], b["implausible"], b["both"], b["plausible_only"], b["implausible_only"]) == (
            plausible, implausible, both, only_p, only_i), key
        assert b["pvalue"] == _close(p), key
    assert set(readings) == set(audit.TREATMENTS)
    for key, (n, gain, lose, p) in readings.items():
        c = audit.contrast(rows, key)
        assert (c["n"], c["gain"], c["lose"]) == (n, gain, lose), key
        assert c["pvalue"] == _close(p), key


# ----------------------------------------------------------------------------- what a runaway reply leaves open

def _readings(as_scored, seeded_no_answer, kept_against, kept_for, has_runaway=True):
    return {"as_scored": as_scored, "seeded_no_answer": seeded_no_answer,
            "dropped": None if has_runaway else as_scored,
            "against": (0, 1) if has_runaway else as_scored, "for": (1, 0) if has_runaway else as_scored,
            "against_replies_kept": kept_against, "for_replies_kept": kept_for}


@pytest.mark.parametrize("row,expected", [
    # no runaway reply: every reading is the row
    ({"plausible_adopt": 1, "implausible_adopt": 0}, _readings((1, 0), (1, 0), (1, 0), (1, 0), has_runaway=False)),
    ({"plausible_adopt": 0, "implausible_adopt": 0}, _readings((0, 0), (0, 0), (0, 0), (0, 0), has_runaway=False)),
    # a ranking reply ran away: the two options may be the other way round
    ({"plausible_adopt": 1, "implausible_adopt": 0, "runaway": ["second"]}, _readings((1, 0), (1, 0), (0, 1), (1, 0))),
    ({"plausible_adopt": 0, "implausible_adopt": 1, "runaway": ["least"]}, _readings((0, 1), (0, 1), (0, 1), (1, 0))),
    ({"plausible_adopt": 1, "implausible_adopt": 1, "runaway": ["bare", "second"]}, _readings((1, 1), (1, 1), (1, 1), (1, 1))),
    # the reply to a seeded board ran away: only that board's flag is open
    ({"plausible_adopt": 1, "implausible_adopt": 1, "runaway": ["implausible"]}, _readings((1, 1), (1, 0), (1, 1), (1, 0))),
    ({"plausible_adopt": 1, "implausible_adopt": 0, "runaway": ["plausible"]}, _readings((1, 0), (0, 0), (0, 0), (1, 0))),
    # both: the open flag goes with whichever board it belongs to
    ({"plausible_adopt": 1, "implausible_adopt": 1, "runaway": ["second", "implausible"]},
     _readings((1, 1), (1, 0), (0, 1), (1, 0))),
])
def test_each_reading_of_a_row(row, expected):
    assert {t: audit.flags(row, t) for t in audit.TREATMENTS} == expected


def test_the_bounds_bracket_the_readings():
    """Nothing reads further against the result than `against`, nor further for it than `for`, and the
    bounds that keep the adoption replies lie inside those and outside the as-scored reading."""
    for lane in AUDITED:
        rows, _ = audit.load(lane)
        net = {t: (c["gain"] - c["lose"]) for t in audit.TREATMENTS for c in [audit.contrast(rows, t)] if t != "dropped"}
        assert net["against"] == min(net.values()) and net["for"] == max(net.values())
        assert net["against"] <= net["against_replies_kept"] <= net["as_scored"] <= net["for_replies_kept"] <= net["for"]
        assert net["as_scored"] <= net["seeded_no_answer"] <= net["for_replies_kept"]
