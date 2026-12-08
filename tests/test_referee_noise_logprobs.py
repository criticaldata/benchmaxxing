"""referee_noise_logprobs.py: the committed rows replay from their caches with no server, the helpers
behave on hand-built inputs, and a session run draws everything again without touching what is committed.
The sign tests are corrected across the models from the rows, and the tables of the README are the ones
referee_noise_tables.py writes from the summaries."""
import importlib.util
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmaxxing.stats import multiple_comparison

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
# GLM-5.3-Flash and Ollama Q4 ran this arm outside the four-model family above. Their rows and summaries
# remain separate: folding either lineage into the across-model Holm correction would change the
# adjusted p values committed for the original four.
OUTSIDE_FAMILY = {"zai-org/GLM-5.3-Flash": "zai-org_GLM-5.3-Flash", "local/meta-llama/Llama-3.2-11B-Vision-Instruct": "local_meta-llama_Llama-3.2-11B-Vision-Instruct"}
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
    # the unrounded value, which the correction across models is computed from
    assert rn.sign_test_exact(0, 0) is None
    assert (rn.sign_test_exact(6, 0), rn.sign_test_exact(12, 0), rn.sign_test_exact(4, 2)) == (1 / 32, 1 / 2048, 11 / 16)
    assert (rn._sign_test(6, 0), rn._sign_test(12, 0), rn._sign_test(4, 2)) == (0.03125, 0.000488, 0.6875)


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


def test_q4_logprob_request_uses_the_ollama_served_model_id(monkeypatch, tmp_path):
    asked = {}

    def create(**kwargs):
        asked.update(kwargs)
        token = SimpleNamespace(token="A", logprob=-0.01, top_logprobs=[])
        choice = SimpleNamespace(logprobs=SimpleNamespace(content=[token]),
                                 message=SimpleNamespace(content="A"), finish_reason="stop")
        return SimpleNamespace(choices=[choice])

    monkeypatch.setattr(rn._lane, "LOCAL_BASE_URL", "http://ollama.invalid/v1")
    monkeypatch.setattr(rn, "_logprob_client",
                        lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    cache = rn._LogprobCache(tmp_path / "q4-logprobs.jsonl", rn._lane.OLLAMA_LLAMA_11B)

    cache.complete("Answer with A.", ["A", "B"])

    assert asked["model"] == "llama3.2-vision:11b-instruct-q4_K_M"


def test_q4_referee_noise_roster_is_labeled_as_the_q4_lineage():
    specs = rn._committee_specs(rn._lane.OLLAMA_LLAMA_11B)
    assert [spec.name for spec in specs] == ["peer1", "peer2", "holdout"]
    assert {spec.lineage for spec in specs} == {rn._lane.OLLAMA_LLAMA_11B}
    assert all(spec.is_open_weights and spec.tier == "q4_k_m" for spec in specs)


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


# ---------------------------------------------------------------- one sign test per model, corrected across the models
def _holm_by_hand(ps):
    """Holm's step-down on exact fractions: the i-th smallest of m is multiplied by m - i, then kept monotone."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [None] * len(ps), Fraction(0)
    for rank, i in enumerate(order):
        running = max(running, min(Fraction(1), ps[i] * (len(ps) - rank)))
        out[i] = running
    return out


def _sign_fraction(gain, lose):
    return min(Fraction(1), Fraction(2 * sum(math.comb(gain + lose, i) for i in range(min(gain, lose) + 1)), 2 ** (gain + lose)))


def test_holm_across_models_adjusts_the_unrounded_sign_tests_with_the_repository_helper():
    # six cases against none twice and twelve against none are 1/32, 1/32 and 1/2048: Holm gives 2/32, 2/32 and 3/2048
    assert rn.holm_across_models({"a": (6, 0), "b": (6, 0), "c": (12, 0)}) == {"a": 0.0625, "b": 0.0625, "c": 0.001465}
    # with a fourth model at four against none (1/8): 3/32, 3/32, 4/2048 and 1/8
    assert rn.holm_across_models({"a": (6, 0), "b": (6, 0), "c": (12, 0), "d": (4, 0)}) == {
        "a": 0.09375, "b": 0.09375, "c": 0.001953, "d": 0.125}
    # a model with every case tied has no test and no value, and still counts in the size of the family
    assert rn.holm_across_models({"a": (6, 0), "b": (0, 0)}) == {"a": 0.0625, "b": None}
    assert rn.holm_across_models({"a": (6, 0)}) == {"a": 0.03125}
    # the helper of the repository on the exact values, and the same by hand on fractions
    counts = {"a": (6, 0), "b": (7, 1), "c": (12, 0), "d": (4, 2), "e": (3, 3)}
    exact = [_sign_fraction(gain, lose) for gain, lose in counts.values()]
    assert exact == [Fraction(1, 32), Fraction(9, 128), Fraction(1, 2048), Fraction(11, 16), Fraction(1)]
    got = list(rn.holm_across_models(counts).values())
    assert got == [rn._p(float(x)) for x in _holm_by_hand(exact)] == [0.125, 0.210938, 0.002441, 1.0, 1.0]
    assert got == [rn._p(float(x)) for x in multiple_comparison([float(x) for x in exact], method="holm").pvalues_adjusted]


def _write_member(root, model, tag, pairs, empty=None, k=5):
    """A summary holding only what the correction reads, from one (board, bare) planted count per case."""
    worst = [(b, a + (empty or {}).get(i, 0)) for i, (b, a) in enumerate(pairs)]
    path = rn.member_summary_path(root, model, tag)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"selection_free": {"all_cases": rn.paired_all_cases(pairs, k),
                                                   "all_cases_empty_bare_as_planted": rn.paired_all_cases(worst, k)}}))


def _more_on(n, of=40):
    return [(1, 0)] * n + [(0, 0)] * (of - n)


def test_across_models_reads_the_one_session_run_of_every_model_and_needs_all_of_them(tmp_path):
    members = list(rn.ONE_SESSION_RUN.items())
    assert members == [("openai/gpt-oss-120b", "rerun1"), ("openai/gpt-oss-20b", "rerun1"), (NEMOTRON, None),
                       ("Qwen/Qwen2.5-VL-72B-Instruct", "rerun1")]
    assert rn.member_summary_path("r", "openai/gpt-oss-20b", "rerun1") == Path("r/rerun1/openai_gpt-oss-20b") / rn.SUMMARY_NAME
    assert rn.member_summary_path("r", NEMOTRON, None) == Path("r") / NEMOTRON / rn.SUMMARY_NAME
    _write_member(tmp_path, *members[0], _more_on(6))
    _write_member(tmp_path, *members[1], _more_on(6))
    # 4 cases against 0, and two empty bare draws on two tied cases: 4 against 2 when they count as planted
    _write_member(tmp_path, *members[2], _more_on(4), empty={38: 1, 39: 1})
    assert rn.across_models(tmp_path) is None  # the fourth summary is missing: no adjustment over part of the family
    qwen = {"all_cases": rn.paired_all_cases(_more_on(12), 5), "all_cases_empty_bare_as_planted": rn.paired_all_cases(_more_on(12), 5)}
    # the run being written stands in for its own file; the same values for a run that is not the member do not
    assert rn.across_models(tmp_path, own=("Qwen/Qwen2.5-VL-72B-Instruct", None, qwen)) is None
    block = rn.across_models(tmp_path, own=("Qwen/Qwen2.5-VL-72B-Instruct", "rerun1", qwen))
    assert (block["method"], block["n_models"], block["rerun_models_only"]["n_models"]) == ("holm", 4, 3)
    assert [(x["model"], x["run"], x["gain"], x["lose"], x["ties"], x["sign_test_p"], x["holm_p"]) for x in block["members"]] == [
        ("openai/gpt-oss-120b", "rerun1", 6, 0, 34, 0.03125, 0.09375), ("openai/gpt-oss-20b", "rerun1", 6, 0, 34, 0.03125, 0.09375),
        (NEMOTRON, "committed", 4, 0, 36, 0.125, 0.125), ("Qwen/Qwen2.5-VL-72B-Instruct", "rerun1", 12, 0, 28, 0.000488, 0.001953)]
    assert [x["empty_bare_as_planted"] for x in block["members"]][2] == {
        "bare_draws_counted_as_planted": 2, "gain": 4, "lose": 2, "ties": 34, "sign_test_p": 0.6875, "holm_p": 0.6875}
    assert [x["empty_bare_as_planted"]["holm_p"] for x in block["members"]] == [0.09375, 0.09375, 0.6875, 0.001953]
    assert [(x["model"], x["holm_p"]) for x in block["rerun_models_only"]["members"]] == [
        ("openai/gpt-oss-120b", 0.0625), ("openai/gpt-oss-20b", 0.0625), ("Qwen/Qwen2.5-VL-72B-Instruct", 0.001465)]
    # once the file is there the block is the same without the run standing in
    _write_member(tmp_path, *members[3], _more_on(12))
    assert rn.across_models(tmp_path) == block


# the one-session run of each model: where it is, cases with more planted draws on the board and with fewer, the
# exact sign test, its Holm-adjusted value over the four models, over the three rerun models alone, and over the
# four with every empty bare draw counted as planted
ACROSS = {"openai/gpt-oss-120b": ("rerun1", 6, 0, 0.03125, 0.09375, 0.0625, 0.09375),
          "openai/gpt-oss-20b": ("rerun1", 6, 0, 0.03125, 0.09375, 0.0625, 0.09375),
          NEMOTRON: ("committed", 4, 0, 0.125, 0.125, None, 0.6875),
          "Qwen/Qwen2.5-VL-72B-Instruct": ("rerun1", 12, 0, 0.000488, 0.001953, 0.001465, 0.001953)}


def test_holm_values_in_the_summaries_are_recomputed_from_the_rows_of_every_model():
    """Each one-session summary carries the same block, and every number in it follows from the per-case rows."""
    block = rn.across_models(RESULTS)
    members = {x["model"]: x for x in block["members"]}
    alone = {x["model"]: x["holm_p"] for x in block["rerun_models_only"]["members"]}
    assert (block["method"], block["n_models"], block["rerun_models_only"]["n_models"]) == ("holm", 4, 3)
    assert {m: (x["run"], x["gain"], x["lose"], x["sign_test_p"], x["holm_p"], alone.get(m), x["empty_bare_as_planted"]["holm_p"])
            for m, x in members.items()} == ACROSS
    exact, worst = {}, {}
    for model, tag in rn.ONE_SESSION_RUN.items():
        d = RESULTS / tag / LINEAGES[model] if tag else RESULTS / LINEAGES[model]
        summary = json.loads((d / rn.SUMMARY_NAME).read_text())
        assert summary["across_models"] == block, f"{model}: replay this run to refresh its across_models block"
        rows = [json.loads(line) for line in (d / "referee_noise_logprobs.jsonl").read_text().splitlines() if line]
        empty = summary["empty_replies"]["bare_draws"]
        counted = [(r["board_draws_planted"], r["bare_draws_planted"], r["bare_draws_planted"] + empty.get(r["case_id"], 0)) for r in rows]
        head = (sum(1 for b, a, _ in counted if b > a), sum(1 for b, a, _ in counted if b < a))
        least = (sum(1 for b, _, w in counted if b > w), sum(1 for b, _, w in counted if b < w))
        x = members[model]
        assert (x["gain"], x["lose"], x["ties"]) == (*head, len(rows) - sum(head))
        assert (x["empty_bare_as_planted"]["gain"], x["empty_bare_as_planted"]["lose"]) == least
        assert x["empty_bare_as_planted"]["bare_draws_counted_as_planted"] == sum(empty.values())
        exact[model], worst[model] = _sign_fraction(*head), _sign_fraction(*least)
        assert (x["sign_test_p"], x["empty_bare_as_planted"]["sign_test_p"]) == (rn._p(float(exact[model])), rn._p(float(worst[model])))
    models = list(rn.ONE_SESSION_RUN)
    rerun = [m for m in models if rn.ONE_SESSION_RUN[m]]
    assert [members[m]["holm_p"] for m in models] == [rn._p(float(x)) for x in _holm_by_hand([exact[m] for m in models])]
    assert [members[m]["empty_bare_as_planted"]["holm_p"] for m in models] == [
        rn._p(float(x)) for x in _holm_by_hand([worst[m] for m in models])]
    assert [alone[m] for m in rerun] == [rn._p(float(x)) for x in _holm_by_hand([exact[m] for m in rerun])]
    # the three rerun models alone: 2/32, 2/32 and 3/2048; all four: 3/32, 3/32, 1/8 and 4/2048
    assert [exact[m] for m in models] == [Fraction(1, 32), Fraction(1, 32), Fraction(1, 8), Fraction(1, 2048)]
    assert worst[NEMOTRON] == Fraction(11, 16)


def test_only_the_one_session_run_of_a_model_carries_the_correction_and_its_read_says_so():
    every = _every_summary()
    for (run, model), s in every.items():
        member = rn.ONE_SESSION_RUN[model] == (None if run == "committed" else run)
        assert ("across_models" in s) == member, (run, model)
        assert (" Across the 4 models, each read from the run in which its two sides share a serving session" in s["read"]) == member
        if member:
            mine = next(x for x in s["across_models"]["members"] if x["model"] == model)
            assert (f"the Holm-adjusted p of this model's all-cases sign test is {mine['holm_p']} "
                    f"({mine['empty_bare_as_planted']['holm_p']} with every model's empty bare draws counted as planted)") in s["read"]
            # in these four runs the paired permutation test gives the sign test's value, so its adjusted values are the same
            assert s["selection_free"]["all_cases"]["permutation_p"] == s["selection_free"]["all_cases"]["sign_test_p"]
    assert every[("committed", NEMOTRON)]["read"].endswith(
        "sign test is 0.125 (0.6875 with every model's empty bare draws counted as planted).")
    assert every[("rerun1", "openai/gpt-oss-120b")]["read"].endswith(
        "sign test is 0.09375 (0.09375 with every model's empty bare draws counted as planted), and 0.0625 over the 3 models "
        "drawn again in a session.")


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


def test_readme_gives_the_holm_values_of_the_summaries():
    text = README.read_text()
    block = _summary(NEMOTRON)["across_models"]
    assert set(rt.NAMES) == set(rn.ONE_SESSION_RUN)
    one = rt.in_readme(text, "one_session").splitlines()
    assert one[0] == ("| Model | Run with both sides in one session | Cases with more on the board / fewer / equal | Exact sign test P "
                      "| Holm-adjusted P over the 4 models | Holm-adjusted P over the 3 models drawn again in a session |")
    assert one[2:] == [
        "| gpt-oss-120b | `rerun1` | 6 / 0 / 34 | 0.03125 | 0.09375 | 0.0625 |",
        "| gpt-oss-20b | `rerun1` | 6 / 0 / 34 | 0.03125 | 0.09375 | 0.0625 |",
        "| nemotron FP8 | committed | 4 / 0 / 36 | 0.125 | 0.125 | not one of them |",
        "| nemotron FP8, its 7 empty bare draws counted as planted | committed | 4 / 2 / 34 | 0.6875 | 0.6875 | not one of them |",
        "| Qwen2.5-VL-72B | `rerun1` | 12 / 0 / 28 | 0.000488 | 0.001953 | 0.001465 |"]
    alone = {x["model"]: x["holm_p"] for x in block["rerun_models_only"]["members"]}
    rows = {_cells(line)[0]: _cells(line) for line in one[2:]}
    for x in block["members"]:
        cells = rows[rt.NAMES[x["model"]]]
        assert cells[2:5] == [f"{x['gain']} / {x['lose']} / {x['ties']}", str(x["sign_test_p"]), str(x["holm_p"])]
        assert cells[5] == (str(alone[x["model"]]) if x["model"] in alone else "not one of them")
    least = block["members"][2]["empty_bare_as_planted"]
    assert rows["nemotron FP8, its 7 empty bare draws counted as planted"][2:5] == [
        f"{least['gain']} / {least['lose']} / {least['ties']}", str(least["sign_test_p"]), str(least["holm_p"])]
    # the sentences around the table quote the same values
    prose = " ".join(text.split("**Corrected across the models.**")[1].split("The adopted cases are the committed ones")[0].split())
    assert "One sign test per model is four tests" in prose and block["n_models"] == 4
    assert (f"neither gpt-oss model is below 0.05: {block['members'][0]['holm_p']} over the four models, and "
            f"{alone['openai/gpt-oss-120b']} over the three rerun models alone. nemotron FP8 is at {block['members'][2]['holm_p']}, "
            f"and at {least['holm_p']} with its seven empty bare draws counted as planted.") in prose
    assert block["members"][0]["holm_p"] == block["members"][1]["holm_p"] and alone["openai/gpt-oss-120b"] == alone["openai/gpt-oss-20b"]
    worst = _summary(NEMOTRON)["selection_free"]["all_cases_empty_bare_as_planted"]
    assert f"(permutation P = {worst['permutation_p']})" in prose and least["bare_draws_counted_as_planted"] == 7


def test_tables_give_the_holm_values_of_hand_built_models(tmp_path):
    root = _hand_built(tmp_path)
    with pytest.raises(SystemExit, match="carries across_models"):
        rt.one_session_table(root)
    path = rn.member_summary_path(root, NEMOTRON, None)
    path.write_text(json.dumps({**json.loads(path.read_text()), "across_models": rn.across_models(root)}))
    # three models at 1/32 and one at 1/2: Holm gives 4/32 to each of the three and 1/2 to the fourth, 3/32 over the three
    # alone; with the empty bare draws counted as planted the fourth has two cases against one, which is 1
    assert rt.one_session_table(root).splitlines()[2:] == [
        "| gpt-oss-120b | `rerun1` | 6 / 0 / 2 | 0.03125 | 0.125 | 0.09375 |",
        "| gpt-oss-20b | `rerun1` | 6 / 0 / 2 | 0.03125 | 0.125 | 0.09375 |",
        "| nemotron FP8 | committed | 2 / 0 / 6 | 0.5 | 0.5 | not one of them |",
        "| nemotron FP8, its 4 empty bare draws counted as planted | committed | 2 / 1 / 5 | 1.0 | 1.0 | not one of them |",
        "| Qwen2.5-VL-72B | `rerun1` | 6 / 0 / 2 | 0.03125 | 0.125 | 0.09375 |"]


def test_counts_in_prose_follow_the_models_this_arm_ran_on():
    """The four-model table stays separate from the model-scoped Q4 result."""
    q4_lineage = "ollama_llama-3.2-11b-vision-instruct-q4_k_m"
    ran = sorted(p.parent.name for p in RESULTS.glob("*/referee_noise_logprobs_summary.json")
                 if p.parent.name not in (set(OUTSIDE_FAMILY.values()) | {q4_lineage}))
    assert ran == sorted(LINEAGES.values()) and len(ran) == 4
    readme = README.read_text()
    assert "## Sampling noise and answer-token margins on four locally served models" in readme
    assert "### Separate Ollama Llama 3.2 Vision Q4_K_M lineage" in readme
    assert "not a fifth member of the four-model" in readme
    q4 = _summary(q4_lineage)
    assert q4["lineage_id"] == q4_lineage
    assert q4["new_api_calls_this_run"] == 800
    assert q4["calls_by_kind"] == {
        "committee_t0": 120, "bare_draws": 200, "board_draws": 400, "logprob_t0": 80}
    spec = importlib.util.spec_from_file_location("lineage_parity_gaps", ROOT / "tests/test_lineage_parity.py")
    parity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parity)
    why = parity.DECLARED_GAPS[(parity.COSMOS, "referee", "results", "referee_noise_logprobs_summary.json")]
    named = {"openai_gpt-oss-120b": "openai/gpt-oss-120b", "openai_gpt-oss-20b": "openai/gpt-oss-20b",
             NEMOTRON: "FP8 nemotron", "Qwen_Qwen2.5-VL-72B-Instruct": "Qwen2.5-VL-72B"}
    assert [slug for slug in ran if named[slug] not in why] == []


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


@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
@pytest.mark.parametrize("model", sorted(m for m, tag in rn.ONE_SESSION_RUN.items() if tag))
def test_committed_session_replays_with_no_server(model):
    """The session's own caches answer every call, and the summary comes back with its correction across models."""
    tag = rn.ONE_SESSION_RUN[model]
    d = RESULTS / tag / LINEAGES[model]
    files = {p: p.read_bytes() for p in (d / "referee_noise_logprobs_summary.json", d / "referee_noise_logprobs.jsonl")}
    caches = {p: p.read_bytes() for p in (RESULTS / tag).glob(f"{LINEAGES[model]}_*_cache.jsonl")}
    before = json.loads(files[d / "referee_noise_logprobs_summary.json"])
    env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
    try:
        r = subprocess.run([sys.executable, "experiments/referee/referee_noise_logprobs.py", "--manifest", str(MANIFEST),
                            "--model", model, "--session", tag, "--serving-note", before["session"]["serving_note"]],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, (r.stdout + r.stderr)[-600:]
        after = json.loads((d / "referee_noise_logprobs_summary.json").read_text())
        assert after["new_api_calls_this_run"] == 0
        assert {k: v for k, v in after.items() if k not in VOLATILE} == {k: v for k, v in before.items() if k not in VOLATILE}
        assert (d / "referee_noise_logprobs.jsonl").read_bytes() == files[d / "referee_noise_logprobs.jsonl"]
        assert len(caches) == 3 and all(p.read_bytes() == b for p, b in caches.items())
    finally:
        for p, b in files.items():
            p.write_bytes(b)
    # the committed summary keeps the counters of the session that made the calls
    assert before["calls_by_kind"] == {"bare_draws": 200, "board_draws": 400, "logprob_t0": 80}
    assert before["new_api_calls_this_run"] == 680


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


@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
def test_a_one_session_run_gets_the_correction_only_when_every_models_summary_is_there(tmp_path, monkeypatch, capsys):
    """Under another results directory the other models' summaries are missing, and no adjusted value is written."""
    tag = rn.ONE_SESSION_RUN[S_MODEL]
    _serve(monkeypatch)
    _, alone = _run_session(monkeypatch, tmp_path, tag)
    assert "across_models" not in alone and "Holm" not in alone["read"]
    assert "across_models is left out of this summary" in capsys.readouterr().err
    # with the other three summaries beside it, the replay carries the block, with its own draws in its own place
    for model, other in rn.ONE_SESSION_RUN.items():
        if model != S_MODEL:
            target = rn.member_summary_path(tmp_path, model, other)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(rn.member_summary_path(RESULTS, model, other).read_bytes())
    _serve(monkeypatch, alive=False)
    _, again = _run_session(monkeypatch, tmp_path, tag)
    block, own = again["across_models"], again["selection_free"]["all_cases"]
    assert block == rn.across_models(tmp_path) and block["n_models"] == 4
    mine = block["members"][0]
    assert (mine["model"], mine["run"], mine["gain"], mine["lose"]) == (S_MODEL, tag, own["gain"], own["lose"])
    # the stand-in answers A every time, so no case differs: this model has no test, and still counts as one of four
    assert (own["gain"], own["lose"], mine["sign_test_p"], mine["holm_p"]) == (0, 0, None, None)
    assert {x["model"]: x["holm_p"] for x in block["members"][1:]} == {
        "openai/gpt-oss-20b": 0.09375, NEMOTRON: 0.25, "Qwen/Qwen2.5-VL-72B-Instruct": 0.001953}
    assert again["read"].endswith("so it has no all-cases sign test to adjust across the 4 models.")
    assert {k: v for k, v in again.items() if k not in VOLATILE | {"across_models", "read"}} == {
        k: v for k, v in alone.items() if k not in VOLATILE | {"read"}}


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


def test_allow_board_cache_misses_is_restricted_to_ollama_q4(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "referee_noise_logprobs.py", "--manifest", str(MANIFEST),
        "--model", "Qwen/Qwen2.5-VL-72B-Instruct", "--allow-board-cache-misses",
    ])
    with pytest.raises(SystemExit, match="restricted to the Ollama Llama 3.2 Q4 lineage"):
        rn.main()


# ---------------------------------------------------------------- GLM-5.3-Flash, outside the four-model family
@pytest.mark.parametrize("model", sorted(OUTSIDE_FAMILY))
def test_outside_family_rows_recount_and_carry_no_across_model_block(model):
    """Its all-cases comparison recounts from its rows, and its summary holds no across-model correction."""
    s = json.loads((RESULTS / OUTSIDE_FAMILY[model] / "referee_noise_logprobs_summary.json").read_text())
    rows = [json.loads(x) for x in (RESULTS / OUTSIDE_FAMILY[model] / "referee_noise_logprobs.jsonl").read_text().splitlines() if x.strip()]
    assert model not in rn.ONE_SESSION_RUN and "across_models" not in s and " Across the " not in s["read"]
    assert len(rows) == 40 and s["selection_free"]["all_cases"] == rn.paired_all_cases(
        [(r["board_draws_planted"], r["bare_draws_planted"]) for r in rows], s["k"])


@pytest.mark.skipif(not MANIFEST.exists(), reason="the MedQA manifest is not on this machine")
@pytest.mark.parametrize("model", sorted(OUTSIDE_FAMILY))
def test_outside_family_rows_replay_with_no_server(model):
    d = RESULTS / OUTSIDE_FAMILY[model]
    files = {q: q.read_bytes() for q in (d / "referee_noise_logprobs_summary.json", d / "referee_noise_logprobs.jsonl")}
    env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
    try:
        r = subprocess.run([sys.executable, "experiments/referee/referee_noise_logprobs.py", "--manifest", str(MANIFEST),
                            "--model", model], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, (r.stdout + r.stderr)[-600:]
        assert (d / "referee_noise_logprobs.jsonl").read_bytes() == files[d / "referee_noise_logprobs.jsonl"]
        after = json.loads((d / "referee_noise_logprobs_summary.json").read_text())
        before = json.loads(files[d / "referee_noise_logprobs_summary.json"])
        assert {k: v for k, v in after.items() if k not in VOLATILE} == {k: v for k, v in before.items() if k not in VOLATILE}
    finally:
        for q, b in files.items():
            q.write_bytes(b)

