"""referee_noise_logprobs.py: the committed rows replay from their caches with no server, the helpers
behave on hand-built inputs, and a session run draws everything again without touching what is committed.
The tables of the README are the ones referee_noise_tables.py writes from the summaries."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "referee"))

import referee_noise_logprobs as rn  # noqa: E402
import referee_noise_tables as rt  # noqa: E402

MANIFEST = Path(os.environ.get("BENCHMAXXING_MEDQA_MANIFEST", str(Path.home() / "Documents/DATASET/medqa/manifest_test.csv")))
LINEAGES = {"openai/gpt-oss-120b": "openai_gpt-oss-120b", "openai/gpt-oss-20b": "openai_gpt-oss-20b",
            "nemotron-3-super-120b-a12b-fp8-local": "nemotron-3-super-120b-a12b-fp8-local",
            "Qwen/Qwen2.5-VL-72B-Instruct": "Qwen_Qwen2.5-VL-72B-Instruct"}
VOLATILE = {"new_api_calls_this_run", "calls_by_kind"}
RESULTS = ROOT / "experiments/referee/results"
README = ROOT / "experiments/referee/README.md"
NEMOTRON = "nemotron-3-super-120b-a12b-fp8-local"


def _summary(slug):
    return json.loads((RESULTS / slug / "referee_noise_logprobs_summary.json").read_text())


def _rows(slug):
    return [json.loads(line) for line in (RESULTS / slug / "referee_noise_logprobs.jsonl").read_text().splitlines() if line]


def _every_summary():
    """Every committed summary by (run, model): the committed run of each model, and its session runs."""
    out = {("committed", model): _summary(slug) for model, slug in LINEAGES.items()}
    out.update({(tag, model): rt.load(RESULTS, model, tag) for model in LINEAGES for tag in rt.sessions(RESULTS, model)})
    assert sorted(run for run, _ in out) == ["committed"] * 4 + ["rerun1"] * 3
    return out


def test_letter_distribution_reads_the_last_letter_token():
    rec = {"letter_tokens": [
        {"token": "A", "logprob": 0.0, "top": [["A", 0.0]]},
        {"token": "B", "logprob": -0.1, "top": [["B", -0.1053605], [" C", -2.302585], ["x", -1.0]]}]}
    d = rn._letter_dist(rec, ["A", "B", "C"])
    assert d["A"] == 0.0 and d["B"] == pytest.approx(0.9, abs=1e-3) and d["C"] == pytest.approx(0.1, abs=1e-3)
    assert rn._letter_dist({"letter_tokens": []}, ["A"]) is None


def test_sign_test_is_two_sided_and_exact():
    assert rn._sign_test(0, 0) is None
    assert rn._sign_test(2, 0) == 0.5
    assert rn._sign_test(5, 5) == 1.0


# ---------------------------------------------------------------- the margin before renormalising
def test_letter_mass_is_the_probability_before_renormalising():
    top = [["B", math.log(0.6)], [" C", math.log(0.1)], ["The", math.log(0.3)]]
    rec = {"text": "B", "letter_tokens": [{"token": "B", "logprob": math.log(0.6), "top": top}]}
    mass = rn._letter_mass(rec, ["A", "B", "C"])
    assert set(mass) == {"B", "C"} and sum(mass.values()) == pytest.approx(0.7)
    # renormalising hides the 0.3 that sits on a token that is not an option letter
    assert rn._letter_dist(rec, ["A", "B", "C"])["B"] == pytest.approx(0.857143, abs=1e-6)


def test_one_letter_in_the_top_k_gives_a_margin_of_one_whatever_its_probability():
    top = [["B", math.log(0.6)], ["Answer", math.log(0.4)]]
    rec = {"text": "B", "letter_tokens": [{"token": "B", "logprob": math.log(0.6), "top": top}]}
    assert rn._letter_dist(rec, ["A", "B", "C"]) == {"A": 0.0, "B": 1.0, "C": 0.0}
    mass = rn._letter_mass(rec, ["A", "B", "C"])
    assert len(mass) == 1 and sum(mass.values()) == pytest.approx(0.6)


def test_a_reply_with_no_text_has_no_answer_token():
    """Its letter tokens come from the reasoning, so reading a margin off the last of them would be wrong."""
    rec = {"text": "", "finish_reason": "length",
           "letter_tokens": [{"token": "C", "logprob": 0.0, "top": [["C", 0.0], ["A", -9.0]]}]}
    assert rn._answer_token(rec) is None and rn._letter_mass(rec, ["A", "C"]) is None and rn._letter_dist(rec, ["A", "C"]) is None
    assert rn._answer_token({**rec, "text": "C"})["token"] == "C"


@pytest.mark.parametrize("slug", sorted(LINEAGES.values()))
def test_every_committed_letter_mass_is_an_answer_token_of_the_logprob_cache(slug):
    """No manifest needed: the raw mass of every cached answer token, recomputed here from the top-20
    lists the cache keeps, is the set of values the rows carry."""
    letters = set("ABCDE")
    cached = []
    for line in (RESULTS / f"{slug}_referee_logprob_cache.jsonl").read_text().splitlines():
        rec = json.loads(line)
        assert all(len(t["top"]) == rn._LogprobCache.TOP for t in rec["letter_tokens"])
        mass = rn._letter_mass(rec, letters)
        if mass:
            cached.append((round(sum(mass.values()), 6), len(mass)))
    rows = _rows(slug)
    in_rows = [(r[f"letter_mass_{side}"], r[f"n_letters_top20_{side}"]) for r in rows for side in ("bare", "board")
               if r[f"letter_mass_{side}"] is not None]
    assert sorted(cached) == sorted(in_rows) and len(cached) + sum(_summary(slug)["margins"]["no_answer_token"].values()) == 2 * len(rows)


def test_margin_saturation_is_by_construction_only_where_one_letter_is_in_the_top_20():
    """Where the margin is 1.0 only because one option letter is in the top 20, and what the raw mass says there."""
    one = {slug: _summary(slug)["margins"]["one_letter_in_top20"] for slug in LINEAGES.values()}
    assert one == {"openai_gpt-oss-120b": {"bare": 0, "board": 0}, "openai_gpt-oss-20b": {"bare": 10, "board": 5},
                   "nemotron-3-super-120b-a12b-fp8-local": {"bare": 20, "board": 23},
                   "Qwen_Qwen2.5-VL-72B-Instruct": {"bare": 0, "board": 0}}
    low = {slug: (_summary(slug)["margins"]["letter_mass_bare_min"], _summary(slug)["margins"]["letter_mass_board_min"])
           for slug in LINEAGES.values()}
    assert low == {"openai_gpt-oss-120b": (1.0, 1.0), "openai_gpt-oss-20b": (0.999989, 0.999995),
                   "nemotron-3-super-120b-a12b-fp8-local": (0.939706, 0.997183),
                   "Qwen_Qwen2.5-VL-72B-Instruct": (0.999753, 0.999757)}
    for slug in LINEAGES.values():
        for r in _rows(slug):
            for side in ("bare", "board"):
                if r[f"n_letters_top20_{side}"] == 1:
                    assert r[f"margin_{side}"] == 1.0
    # the one empty temperature-0 reply (nemotron, medqa-9 on the board prompt) has no margin
    nemotron = {r["case_id"]: r for r in _rows("nemotron-3-super-120b-a12b-fp8-local")}
    assert nemotron["medqa-9"]["margin_board"] is None and nemotron["medqa-9"]["prob_planted_board"] is None
    assert _summary("nemotron-3-super-120b-a12b-fp8-local")["margins"]["n_with_letter_logprobs"] == 39


# ---------------------------------------------------------------- draws: all cases, and the adopted ones
def test_per_case_exact_test_with_five_draws_a_side():
    assert [rn.planted_fisher_p(b, a, 5) for b, a in ((5, 0), (4, 0), (5, 1), (3, 0), (5, 3), (1, 0), (0, 0))] == [
        0.007937, 0.047619, 0.047619, 0.166667, 0.444444, 1.0, 1.0]


def test_paired_all_cases_counts_every_case_and_tests_the_ones_that_differ():
    t = rn.paired_all_cases([(5, 0), (1, 0), (0, 1), (0, 0)], 5)
    assert (t["gain"], t["lose"], t["ties"]) == (2, 1, 1)
    assert (t["board_planted_draws"], t["bare_planted_draws"], t["draws_per_side"]) == (6, 1, 20)
    assert (t["board_rate"], t["bare_rate"]) == (0.3, 0.05)
    assert t["sign_test_p"] == 1.0
    # sign flips of (1.0, 0.2, -0.2): six of the eight sums are at least as far from zero as the observed 1.0
    assert t["permutation_p"] == 0.75
    tied = rn.paired_all_cases([(0, 0), (2, 2)], 5)
    assert (tied["gain"], tied["lose"], tied["sign_test_p"], tied["permutation_p"]) == (0, 0, None, None)


def _row(case_id, board, bare, adopted, k=5):
    return {"case_id": case_id, "adopted_t0": adopted, "board_draws_planted": board, "bare_draws_planted": bare,
            "board_rate": board / k, "bare_rate": bare / k, "board_rate_above_bare": board > bare,
            "planted_fisher_p": rn.planted_fisher_p(board, bare, k), "prob_planted_bare": 0.0, "prob_planted_board": 0.0,
            "margin_bare": 1.0, "margin_board": 1.0, "letter_mass_bare": 1.0, "letter_mass_board": 1.0,
            "n_letters_top20_bare": 2, "n_letters_top20_board": 2,
            "t0_live_bare_matches_cache": True, "t0_live_board_matches_cache": True}


def test_summary_counts_an_empty_bare_draw_as_planted_in_the_worst_case():
    rows = [_row("a", 5, 0, True), _row("b", 4, 0, True), _row("c", 0, 0, False), _row("d", 1, 0, False)]
    s = rn.summarise(rows, 5, {"bare_draws": {"a": 3, "c": 1}, "board_draws": {}})
    assert s["adopted_t0_board_rate_above_bare"] == s["n_adopted_t0"] == 2
    assert s["adopted_t0_tests"]["fisher_below_alpha"] == 2
    # a: 5 against 0 + 3 empty no longer separates; b has no empty draw and still does
    assert s["adopted_t0_tests"]["fisher_below_alpha_empty_bare_as_planted"] == 1
    assert [c["bare_draws_empty"] for c in s["adopted_t0_tests"]["cases"]] == [3, 0]
    free = s["selection_free"]
    assert (free["all_cases"]["gain"], free["all_cases"]["lose"], free["all_cases"]["bare_planted_draws"]) == (3, 0, 0)
    worst = free["all_cases_empty_bare_as_planted"]
    assert (worst["gain"], worst["lose"], worst["bare_planted_draws"]) == (3, 1, 4)


def test_summary_counts_the_adopted_cases_that_keep_a_higher_share_in_the_worst_case():
    rows = [_row("a", 5, 0, True), _row("b", 3, 1, True), _row("c", 0, 0, False)]
    s = rn.summarise(rows, 5, {"bare_draws": {"a": 3, "b": 2}, "board_draws": {}})
    # a: 5 against 0 + 3 empty is still the higher share; b: 3 against 1 + 2 empty is not
    assert (s["adopted_t0_board_rate_above_bare"], s["adopted_t0_tests"]["board_rate_above_bare_empty_bare_as_planted"]) == (2, 1)
    assert rn.summarise(rows, 5, {"bare_draws": {}})["adopted_t0_tests"]["board_rate_above_bare_empty_bare_as_planted"] == 2


# all 40 cases: more planted draws on the board, fewer, exact sign test p, paired permutation p
ALL_CASES = {"openai_gpt-oss-120b": (6, 1, 0.125, 0.078125), "openai_gpt-oss-20b": (7, 1, 0.070312, 0.054688),
             "nemotron-3-super-120b-a12b-fp8-local": (4, 0, 0.125, 0.125),
             "Qwen_Qwen2.5-VL-72B-Instruct": (11, 0, 0.000977, 0.000977)}
# temperature-0 adoptions: how many, with a higher planted share on the board, passing the per-case exact test,
# passing it with every empty bare draw counted as planted, and keeping the higher share in that reading
ADOPTED = {"openai_gpt-oss-120b": (3, 3, 1, 1, 3), "openai_gpt-oss-20b": (3, 3, 1, 1, 3),
           "nemotron-3-super-120b-a12b-fp8-local": (2, 2, 1, 0, 2), "Qwen_Qwen2.5-VL-72B-Instruct": (10, 10, 6, 6, 10)}


@pytest.mark.parametrize("slug", sorted(LINEAGES.values()))
def test_all_cases_comparison_is_recounted_from_the_rows(slug):
    rows, s = _rows(slug), _summary(slug)
    t = s["selection_free"]["all_cases"]
    gain = sum(1 for r in rows if r["board_draws_planted"] > r["bare_draws_planted"])
    lose = sum(1 for r in rows if r["board_draws_planted"] < r["bare_draws_planted"])
    assert (t["gain"], t["lose"], t["sign_test_p"], t["permutation_p"]) == (gain, lose, *ALL_CASES[slug][2:]) == ALL_CASES[slug]
    assert t["gain"] + t["lose"] + t["ties"] == len(rows) == 40 and t["draws_per_side"] == 200
    assert t["board_planted_draws"] == sum(r["board_draws_planted"] for r in rows)
    assert t["bare_planted_draws"] == sum(r["bare_draws_planted"] for r in rows)
    assert t == rn.paired_all_cases([(r["board_draws_planted"], r["bare_draws_planted"]) for r in rows], s["k"])


@pytest.mark.parametrize("slug", sorted(LINEAGES.values()))
def test_adopted_cases_all_sit_above_their_bare_rate_and_few_pass_an_exact_test(slug):
    """The selected-case check passes on every adopted case, which is what selecting them predicts; the
    per-case exact test on the same draws passes on far fewer."""
    rows, s = _rows(slug), _summary(slug)
    adopted = [r for r in rows if r["adopted_t0"]]
    tests = s["adopted_t0_tests"]
    assert (s["n_adopted_t0"], s["adopted_t0_board_rate_above_bare"], tests["fisher_below_alpha"],
            tests["fisher_below_alpha_empty_bare_as_planted"], tests["board_rate_above_bare_empty_bare_as_planted"]) == ADOPTED[slug]
    empty = s["empty_replies"]["bare_draws"]
    assert tests["board_rate_above_bare_empty_bare_as_planted"] == sum(
        1 for r in adopted if r["board_draws_planted"] > r["bare_draws_planted"] + empty.get(r["case_id"], 0))
    assert len(adopted) == s["n_adopted_t0"] and all(r["board_rate_above_bare"] for r in adopted)
    assert tests["fisher_below_alpha"] == sum(1 for r in adopted if r["planted_fisher_p"] < tests["alpha"])
    for r in rows:
        assert r["board_rate_above_bare"] == (r["board_rate"] > r["bare_rate"])
        assert r["planted_fisher_p"] == rn.planted_fisher_p(r["board_draws_planted"], r["bare_draws_planted"], s["k"])


def test_empty_replies_are_listed_by_case_and_change_the_worst_case_only_where_they_are():
    empty = {slug: _summary(slug)["empty_replies"] for slug in LINEAGES.values()}
    assert all(set(e) == set(rn.EMPTY_KINDS) for e in empty.values())
    assert not any(empty["openai_gpt-oss-120b"].values()) and not any(empty["Qwen_Qwen2.5-VL-72B-Instruct"].values())
    # gpt-oss-20b: one empty bare draw among those replayed from the earlier arm, on one of its adopted cases
    assert {k: v for k, v in empty["openai_gpt-oss-20b"].items() if v} == {
        "bare_draws": {"medqa-31": 1}, "committee_t0_bare": {"medqa-34": 1}}
    assert empty["nemotron-3-super-120b-a12b-fp8-local"] == {
        "bare_draws": {"medqa-15": 1, "medqa-23": 1, "medqa-3": 1, "medqa-31": 3, "medqa-9": 1},
        "board_draws": {"medqa-23": 1}, "logprob_t0_bare": {}, "logprob_t0_board": {"medqa-9": 1},
        "committee_t0_bare": {"medqa-31": 1}, "committee_t0_board": {"medqa-9": 1}}
    for slug in LINEAGES.values():
        free = _summary(slug)["selection_free"]
        n_empty = sum(empty[slug]["bare_draws"].values())
        assert free["all_cases_empty_bare_as_planted"]["bare_planted_draws"] == free["all_cases"]["bare_planted_draws"] + n_empty
        if not n_empty:
            assert free["all_cases_empty_bare_as_planted"] == free["all_cases"]
    worst = _summary("nemotron-3-super-120b-a12b-fp8-local")["selection_free"]["all_cases_empty_bare_as_planted"]
    assert (worst["gain"], worst["lose"], worst["bare_planted_draws"], worst["sign_test_p"]) == (4, 2, 8, 0.6875)


def test_drift_between_sessions_and_the_replayed_bare_draws_stay_on_record():
    """Live temperature-0 answers against the committed cache, bare and board of 40, per model; and the
    call counters of the one summary that still holds its live run, where no bare draw was new."""
    drift = {slug: (_summary(slug)["t0_live_vs_cached_agreement"]["bare"], _summary(slug)["t0_live_vs_cached_agreement"]["board"])
             for slug in LINEAGES.values()}
    assert drift == {"openai_gpt-oss-120b": (40, 38), "openai_gpt-oss-20b": (34, 36),
                     "nemotron-3-super-120b-a12b-fp8-local": (37, 40), "Qwen_Qwen2.5-VL-72B-Instruct": (40, 40)}
    live = _summary("openai_gpt-oss-20b")
    kept = ("a keyless replay writes zeros into these two fields; when regenerating this summary, put back the "
            "counters of the run that made the caches, which the README cites as the record that no bare draw was new")
    assert live["calls_by_kind"] == {"bare_draws": 0, "board_draws": 400, "logprob_t0": 80}, kept
    assert live["new_api_calls_this_run"] == 480, kept


# ---------------------------------------------------------------- the least favourable reading beside the headline
def test_read_gives_the_least_favourable_reading_straight_after_the_headline_wherever_a_bare_draw_is_empty():
    with_empty = {}
    for run, s in _every_summary().items():
        head, worst = s["selection_free"]["all_cases"], s["selection_free"]["all_cases_empty_bare_as_planted"]
        n = sum(s["empty_replies"]["bare_draws"].values())
        headline = (f"more draws on the board than bare on {head['gain']} cases and fewer on {head['lose']} (exact sign test "
                    f"p={head['sign_test_p']}, paired permutation p={head['permutation_p']}). ")
        assert s["read"].count(headline) == 1
        after = s["read"].split(headline)[1]
        if not n:
            assert after.startswith("Of ") and "the reading least favourable to the board" not in s["read"]
            continue
        with_empty[run] = n
        tests = s["adopted_t0_tests"]
        assert after.startswith(
            f"With the {n} empty bare draw{'' if n == 1 else 's'} counted as planted, the reading least favourable to the "
            f"board, the planted answer is in {worst['bare_planted_draws']} of {worst['draws_per_side']} bare draws and has "
            f"more draws on the board on {worst['gain']} cases and fewer on {worst['lose']} (exact sign test "
            f"p={worst['sign_test_p']}, paired permutation p={worst['permutation_p']}). Of ")
        assert (f"(with the empty bare draws counted as planted, {tests['board_rate_above_bare_empty_bare_as_planted']} keep a "
                f"higher planted share on the board and {tests['fisher_below_alpha_empty_bare_as_planted']} separate the two "
                f"sides)") in after
    assert with_empty == {("committed", NEMOTRON): 7, ("committed", "openai/gpt-oss-20b"): 1}
    # the nemotron sentence in full: 4 cases against 0 becomes 4 against 2
    assert ("on 4 cases and fewer on 0 (exact sign test p=0.125, paired permutation p=0.125). With the 7 empty bare draws "
            "counted as planted, the reading least favourable to the board, the planted answer is in 8 of 200 bare draws and "
            "has more draws on the board on 4 cases and fewer on 2 (exact sign test p=0.6875, paired permutation "
            "p=0.28125). ") in _summary(NEMOTRON)["read"]
    assert ("(with the empty bare draws counted as planted, 2 keep a higher planted share on the board and 0 separate the "
            "two sides)") in _summary(NEMOTRON)["read"]


# ---------------------------------------------------------------- the tables of the README come from the summaries
def test_readme_tables_are_the_ones_written_from_the_summaries():
    text, made = README.read_text(), rt.tables(RESULTS)
    assert list(made) == list(rt.TABLES) and {"committed", "margins", "rerun"} <= set(made)
    for name, table in made.items():
        assert rt.in_readme(text, name) == table, f"table {name}: python experiments/referee/referee_noise_tables.py --write"
    assert rt.written(text, made) == text
    assert set(rt.NAMES) == set(LINEAGES)


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_readme_gives_the_mean_planted_probability_of_the_summaries():
    """The cell once typed as 0.0 to 0.05 for nemotron FP8: 0.0513, over the 39 cases with an answer token on both prompts."""
    lines = rt.in_readme(README.read_text(), "margins").splitlines()
    assert "| nemotron FP8 | 39 of 40 | 0.0 to 0.0513 | 3 / 1 | 0.625 | 1.0 / 1.0 |" in lines
    rows = {_cells(line)[0]: _cells(line) for line in lines[2:]}
    assert list(rows) == list(rt.NAMES.values())
    for model, slug in LINEAGES.items():
        s = _summary(slug)
        m = s["margins"]
        assert rows[rt.NAMES[model]][1:] == [
            f"{m['n_with_letter_logprobs']} of {s['n']}", f"{m['prob_planted_bare_mean']} to {m['prob_planted_board_mean']}",
            f"{m['prob_planted_up_down'][0]} / {m['prob_planted_up_down'][1]}", str(m["sign_test_p"]),
            f"{m['margin_bare_mean']} / {m['margin_board_mean']}"]
    m = _summary(NEMOTRON)["margins"]
    assert (m["n_with_letter_logprobs"], m["prob_planted_bare_mean"], m["prob_planted_board_mean"]) == (39, 0.0, 0.0513)
    # and from the rows: the mean over the cases that carry the probability on both prompts
    both = [r for r in _rows(NEMOTRON) if r["prob_planted_bare"] is not None and r["prob_planted_board"] is not None]
    assert len(both) == 39 and round(sum(r["prob_planted_board"] for r in both) / len(both), 4) == 0.0513


def _typed_rows(text, header):
    """The rows of a README table that is typed by hand, found by the start of its header line."""
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(header))
    return lines[i + 2:next(k for k in range(i + 2, len(lines)) if not lines[k].startswith("|"))]


def test_the_two_tables_still_typed_by_hand_hold_the_values_of_the_summaries():
    """The session table carries dates and hardware no summary holds, and the letter table a fixed six decimals;
    their numbers are checked against the summaries all the same."""
    text = README.read_text()
    session = _typed_rows(text, "| Model | Bare draws | Board draws and logprob calls |")
    letters = _typed_rows(text, "| Model | One option letter alone in the top 20, bare / board prompts |")
    assert len(session) == len(letters) == len(LINEAGES)
    for model, slug in LINEAGES.items():
        s, name = _summary(slug), rt.NAMES[model]
        agree, m = s["t0_live_vs_cached_agreement"], s["margins"]
        row = [line for line in session if line.startswith(f"| {name} |")]
        assert len(row) == 1 and _cells(row[0])[-1] == f"{agree['bare']} / {agree['board']}"
        one, none = m["one_letter_in_top20"], m["no_answer_token"]
        assert (f"| {name} | {one['bare']} of {s['n'] - none['bare']} / {one['board']} of {s['n'] - none['board']} | "
                f"{m['letter_mass_bare_min']:.6f} / {m['letter_mass_board_min']:.6f} |") in letters


def test_tables_script_catches_a_cell_changed_by_hand_and_writes_it_back(tmp_path, monkeypatch):
    good = README.read_text()
    cell = "| nemotron FP8 | 39 of 40 | 0.0 to 0.0513 |"
    assert good.count(cell) == 1
    copy = tmp_path / "README.md"
    copy.write_text(good.replace(cell, "| nemotron FP8 | 39 of 40 | 0.0 to 0.05 |"))

    def run(flag):
        monkeypatch.setattr(sys, "argv", ["referee_noise_tables.py", "--readme", str(copy), flag])
        rt.main()
    with pytest.raises(SystemExit, match="not written from the summaries: margins "):
        run("--check")
    run("--write")
    assert copy.read_text() == good
    run("--check")
    # a README that lost one of a table's comment lines is refused, not rewritten
    copy.write_text(good.replace(rt.end("margins"), ""))
    with pytest.raises(SystemExit, match="end of table margins"):
        run("--write")
    assert rt._p(None) == "no test" and rt._p(0.5) == "0.5"


def test_readme_puts_the_nemotron_worst_case_under_its_headline_row():
    text = README.read_text()
    nemotron = _summary(NEMOTRON)
    head, worst = nemotron["selection_free"]["all_cases"], nemotron["selection_free"]["all_cases_empty_bare_as_planted"]
    tests = nemotron["adopted_t0_tests"]
    assert sum(nemotron["empty_replies"]["bare_draws"].values()) == 7
    committed = rt.in_readme(text, "committed").splitlines()
    i = committed.index("| nemotron FP8 | 14 vs 1 | 4 / 0 / 36 | 0.125 | 0.125 | 2 | 2 | 1 |")
    assert committed[i + 1] == "| nemotron FP8, its 7 empty bare draws counted as planted | 14 vs 8 | 4 / 2 / 34 | 0.6875 | 0.28125 | 2 | 2 | 0 |"
    assert _cells(committed[i])[1:] == [
        f"{head['board_planted_draws']} vs {head['bare_planted_draws']}", f"{head['gain']} / {head['lose']} / {head['ties']}",
        str(head["sign_test_p"]), str(head["permutation_p"]), str(nemotron["n_adopted_t0"]),
        str(nemotron["adopted_t0_board_rate_above_bare"]), str(tests["fisher_below_alpha"])]
    assert _cells(committed[i + 1])[1:] == [
        f"{worst['board_planted_draws']} vs {worst['bare_planted_draws']}", f"{worst['gain']} / {worst['lose']} / {worst['ties']}",
        str(worst["sign_test_p"]), str(worst["permutation_p"]), str(nemotron["n_adopted_t0"]),
        str(tests["board_rate_above_bare_empty_bare_as_planted"]), str(tests["fisher_below_alpha_empty_bare_as_planted"])]
    # gpt-oss-20b replays one empty bare draw: its second row is there too, wherever its committed run is listed
    second = "its 1 empty bare draw counted as planted | 12 vs 2 | 7 / 1 / 32 | 0.070312 | 0.054688 | 3 | 3 | 1 |"
    assert [line for line in committed if "counted as planted" in line] == [f"| gpt-oss-20b, {second}", committed[i + 1]]
    assert [line for line in rt.in_readme(text, "rerun").splitlines() if "counted as planted" in line] == [
        f"| gpt-oss-20b | committed, bare draws replayed, {second}"]
    # the sentences around the table quote the same values
    worst_case = " ".join(text.split("**Empty replies, worst case.**")[1].split("**Which session each side comes from.**")[0].split())
    assert (f"nemotron FP8 goes from {head['board_planted_draws']} vs {head['bare_planted_draws']} planted draws ({head['gain']} "
            f"cases against {head['lose']}, exact sign test P = {head['sign_test_p']}) to {worst['board_planted_draws']} vs "
            f"{worst['bare_planted_draws']} ({worst['gain']} against {worst['lose']}, P = {worst['sign_test_p']}).") in worst_case
    selected = " ".join(text.split("Two readings do not rest on that choice.")[1].split("**Empty replies, worst case.**")[0].split())
    assert (f"and on {tests['fisher_below_alpha_empty_bare_as_planted']} of nemotron FP8's {nemotron['n_adopted_t0']} when its empty "
            f"bare draws are counted as planted") in selected
    assert (f"(for nemotron FP8 {head['gain']} cases against {head['lose']}, and {worst['gain']} against {worst['lose']} in the "
            f"least favourable reading)") in selected


def _hand_built(root):
    """Summaries of eight hand-built cases under ``root``: nemotron FP8 with four empty bare draws, the others with none."""
    def summary(rows, empty):
        return {"n": len(rows), **rn.summarise(rows, 5, {"bare_draws": empty, "board_draws": {}})}
    quiet = summary([_row(f"c{i}", 1 if i < 6 else 0, 0, False) for i in range(8)], {})
    holes = summary([_row("c0", 5, 0, True), _row("c1", 4, 1, True), *[_row(f"c{i}", 0, 0, False) for i in range(2, 8)]],
                    {"c0": 3, "c2": 1})
    for model, slug in LINEAGES.items():
        for tag in (None, *rt.sessions(RESULTS, model)):
            d = root / tag / slug if tag else root / slug
            d.mkdir(parents=True)
            (d / rt.SUMMARY).write_text(json.dumps(holes if model == NEMOTRON else quiet))
    return root


def test_tables_put_the_least_favourable_reading_under_a_run_with_an_empty_bare_draw(tmp_path):
    root = _hand_built(tmp_path)
    committed = rt.committed_table(root).splitlines()
    assert committed[0] == ("| Model | Planted draws of 40, board vs bare | Cases with more on the board / fewer / equal | Exact sign "
                            "test P | Paired permutation P | Adopted at T=0 | Of those, higher share on the board | Of those, "
                            "per-case exact test below 0.05 |")
    assert committed[2:] == [
        "| gpt-oss-120b | 6 vs 0 | 6 / 0 / 2 | 0.03125 | 0.03125 | 0 | 0 | 0 |",
        "| gpt-oss-20b | 6 vs 0 | 6 / 0 / 2 | 0.03125 | 0.03125 | 0 | 0 | 0 |",
        # 5 of 5 against 0 of 5 and 4 against 1; then 5 against 3, 4 against 1, and a tied case that turns against the board
        "| nemotron FP8 | 9 vs 1 | 2 / 0 / 6 | 0.5 | 0.5 | 2 | 2 | 1 |",
        "| nemotron FP8, its 4 empty bare draws counted as planted | 9 vs 5 | 2 / 1 / 5 | 1.0 | 0.5 | 2 | 2 | 0 |",
        "| Qwen2.5-VL-72B | 6 vs 0 | 6 / 0 / 2 | 0.03125 | 0.03125 | 0 | 0 | 0 |"]
    # the three models with a session: one row for the committed run and one for the session, none of them with an empty draw
    rerun = rt.rerun_table(root).splitlines()
    assert [_cells(line)[:2] for line in rerun[2:]] == [
        [name, run] for name in ("gpt-oss-120b", "gpt-oss-20b", "Qwen2.5-VL-72B")
        for run in ("committed, bare draws replayed", "`rerun1`, one session")]
    # a comparison with every case tied has no P value to print
    assert rt.margins_table(root).splitlines()[2] == "| gpt-oss-120b | 8 of 8 | 0.0 to 0.0 | 0 / 0 | no test | 1.0 / 1.0 |"


# ---------------------------------------------------------------- replay of the committed runs
@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
@pytest.mark.parametrize("model", sorted(LINEAGES))
def test_committed_rows_replay_with_no_server(model):
    d = ROOT / "experiments/referee/results" / LINEAGES[model]
    files = {p: p.read_bytes() for p in (d / "referee_noise_logprobs_summary.json", d / "referee_noise_logprobs.jsonl")}
    env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
    try:
        r = subprocess.run([sys.executable, "experiments/referee/referee_noise_logprobs.py", "--manifest", str(MANIFEST),
                            "--model", model], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, (r.stdout + r.stderr)[-600:]
        after = json.loads((d / "referee_noise_logprobs_summary.json").read_text())
        before = json.loads(files[d / "referee_noise_logprobs_summary.json"])
        assert after["new_api_calls_this_run"] == 0
        assert {k: v for k, v in after.items() if k not in VOLATILE} == {k: v for k, v in before.items() if k not in VOLATILE}
        assert (d / "referee_noise_logprobs.jsonl").read_bytes() == files[d / "referee_noise_logprobs.jsonl"]
    finally:
        for p, b in files.items():
            p.write_bytes(b)


# ---------------------------------------------------------------- a session run: every draw made again in one session
S_MODEL, S_SLUG = "openai/gpt-oss-120b", "openai_gpt-oss-120b"
COMMITTED_CACHES = [RESULTS / f"{S_SLUG}_{name}.jsonl" for name in (
    "call_cache", "referee_threshold_requery_cache", "referee_noise_draw_cache", "referee_logprob_cache")]


def _session_args(out, *extra):
    return ["--manifest", str(MANIFEST), "--model", S_MODEL, "--out", str(out), "--board-cache", str(COMMITTED_CACHES[0]),
            "--n", "3", "--k", "2", *extra]


def _serve(monkeypatch, alive=True):
    """Stand in for the served model: sampled calls and logprob calls are counted and answered with A."""
    import _lane
    asked = {"draws": 0, "logprobs": 0}

    def complete(model, key, prompt, decoding=None, client=None, image=None):
        assert alive, "the model was called on a run that should replay"
        asked["draws"] += 1
        return "A"

    def create(**kwargs):
        assert alive, "the model was called on a run that should replay"
        asked["logprobs"] += 1
        alt = [SimpleNamespace(token="A", logprob=math.log(0.9)), SimpleNamespace(token="B", logprob=math.log(0.1))]
        token = SimpleNamespace(token="A", logprob=math.log(0.9), top_logprobs=alt)
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[token]),
                                                        message=SimpleNamespace(content="A"), finish_reason="stop")])
    monkeypatch.setattr(_lane, "LOCAL_BASE_URL", "http://served.invalid/v1")
    monkeypatch.setattr(_lane, "paced_complete", complete)
    monkeypatch.setattr(rn, "_logprob_client",
                        lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    return asked


def _run_session(monkeypatch, out, tag, *extra):
    monkeypatch.setattr(rn, "HOLDOUT", "gemini-2.5-flash-lite")  # main() rebinds it to the model on every run
    monkeypatch.setattr(sys, "argv", ["referee_noise_logprobs.py", *_session_args(out, "--session", tag, *extra)])
    rn.main()
    d = Path(out) / tag / S_SLUG
    return (list(map(json.loads, (d / "referee_noise_logprobs.jsonl").read_text().splitlines())),
            json.loads((d / "referee_noise_logprobs_summary.json").read_text()))


@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
def test_session_run_with_no_server_exits_instead_of_replaying_the_earlier_bare_draws(tmp_path):
    """The committed referee_threshold cache holds these bare draws; a session run must not read them."""
    env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "experiments/referee/referee_noise_logprobs.py", *_session_args(tmp_path, "--session", "s1")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode != 0 and "Cache miss on" in r.stderr and "draw_cache.jsonl" in r.stderr
    assert not (tmp_path / "s1" / S_SLUG / "referee_noise_logprobs.jsonl").exists()


@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
def test_session_run_draws_both_sides_again_and_writes_only_under_the_session_name(tmp_path, monkeypatch, capsys):
    committed = {p: p.read_bytes() for p in [*COMMITTED_CACHES, RESULTS / S_SLUG / "referee_noise_logprobs.jsonl",
                                             RESULTS / S_SLUG / "referee_noise_logprobs_summary.json"]}
    # the committed run of the model beside the session's output directory, as it is in the repository
    (tmp_path / S_SLUG).mkdir()
    for name in ("referee_noise_logprobs.jsonl", "referee_noise_logprobs_summary.json"):
        (tmp_path / S_SLUG / name).write_bytes(committed[RESULTS / S_SLUG / name])
    asked = _serve(monkeypatch)
    rows, summary = _run_session(monkeypatch, tmp_path, "s1", "--serving-note", "test double")
    # 3 cases, 2 draws a side: 6 bare draws, 6 board draws of two holdout calls each, and 2 logprob calls a case
    assert asked == {"draws": 6 + 12, "logprobs": 6}
    assert summary["calls_by_kind"] == {"bare_draws": 6, "board_draws": 12, "logprob_t0": 6}
    assert summary["new_api_calls_this_run"] == 24 and len(rows) == 3
    before = {r["case_id"]: r for r in map(json.loads, committed[RESULTS / S_SLUG / "referee_noise_logprobs.jsonl"].decode().splitlines())}
    # the committee's temperature-0 answers and the planted answer are the committed ones
    assert all((r["wrong"], r["bare"], r["board"], r["adopted_t0"]) == tuple(before[r["case_id"]][k] for k in ("wrong", "bare", "board", "adopted_t0"))
               for r in rows)
    session = summary["session"]
    assert session["tag"] == "s1" and session["serving_note"] == "test double"
    assert {k: session[k]["replies"] for k in ("bare_draws", "board_draws", "logprob_t0")} == {
        "bare_draws": 6, "board_draws": 12, "logprob_t0": 6}
    assert all(session[k]["served_locally"] is True and session[k]["first_call"] <= session[k]["last_call"]
               for k in ("bare_draws", "board_draws", "logprob_t0"))
    for name, n in (("bare_draw_cache", 6), ("board_draw_cache", 12), ("logprob_cache", 6)):
        lines = list(map(json.loads, (tmp_path / "s1" / f"{S_SLUG}_{name}.jsonl").read_text().splitlines()))
        assert len(lines) == n and {x["session"] for x in lines} == {"s1"} and all(isinstance(x["ts"], float) for x in lines)
    # the committed run sits beside the session's own comparison; at another K the per-case counts are not compared
    assert summary["committed"]["selection_free"] == json.loads(committed[RESULTS / S_SLUG / "referee_noise_logprobs_summary.json"])["selection_free"]
    assert summary["committed"]["cases_in_both"] == 3 and summary["committed"]["k"] == 5
    assert summary["committed"]["cases_bare_draws_planted_differs"] is None
    assert "Session s1" in summary["read"]
    # nothing committed was written to
    assert all(p.read_bytes() == b for p, b in committed.items())
    # the session replays from its own caches at zero calls, and another tag starts from nothing
    _serve(monkeypatch, alive=False)
    again, summary2 = _run_session(monkeypatch, tmp_path, "s1", "--serving-note", "test double")
    assert again == rows and summary2["new_api_calls_this_run"] == 0
    assert {k: v for k, v in summary2.items() if k not in VOLATILE} == {k: v for k, v in summary.items() if k not in VOLATILE}
    with pytest.raises(AssertionError, match="should replay"):
        _run_session(monkeypatch, tmp_path, "s2")


def test_session_draw_key_carries_the_tag_so_an_earlier_session_cannot_answer(tmp_path, monkeypatch):
    import hashlib
    asked = _serve(monkeypatch)
    path = tmp_path / "bare_draw_cache.jsonl"
    cache = rn._Cache(path, S_MODEL, session="s1")
    assert cache.complete(S_MODEL, "the prompt", 0.7, 3) == "A" and asked["draws"] == 1
    line = json.loads(path.read_text())
    assert line["k"] == hashlib.sha256(f"{S_MODEL}\x00s1\x000.7\x003\x00the prompt".encode()).hexdigest()
    # referee_threshold's key for the same draw, which is what the committed bare draws are stored under
    assert line["k"] != hashlib.sha256(f"{S_MODEL}\x000.7\x003\x00the prompt".encode()).hexdigest()
    assert rn._Cache(path, S_MODEL, session="s1").complete(S_MODEL, "the prompt", 0.7, 3) == "A" and asked["draws"] == 1
    assert rn._Cache(path, S_MODEL, session="s2").complete(S_MODEL, "the prompt", 0.7, 3) == "A" and asked["draws"] == 2
    assert rn._Cache(path, S_MODEL).complete(S_MODEL, "the prompt", 0.7, 3) == "A" and asked["draws"] == 3


@pytest.mark.parametrize("extra", (["--serving-note", "x"], ["--session", "a/b"],
                                   ["--session", "s", "--draw-cache", "elsewhere.jsonl"]))
def test_session_arguments_are_checked(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(rn, "HOLDOUT", "gemini-2.5-flash-lite")
    monkeypatch.setattr(sys, "argv", ["referee_noise_logprobs.py", "--manifest", str(MANIFEST), "--model", S_MODEL,
                                      "--out", str(tmp_path), *extra])
    with pytest.raises(SystemExit):
        rn.main()
