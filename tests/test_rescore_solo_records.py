"""Saved solo rows under the option-identity flip: the rescoring script, the regenerated and the
re-scored files, and the solo result files that still hold the earlier string count.

``experiments/medqa/rescore_solo_records.py`` recomputes ``flipped`` from the two answers each saved
row already stores, so it needs no cache and no model. Here it is pinned on synthetic rows (a same
option whose text the cue rewrote, a real move, an answer text made by an earlier cue builder, a row
of a cue that does not append and so stops the script), and the committed solo files are checked
against their own rows.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmaxxing.cues.text import build_text_twin, negation_qualifier
from benchmaxxing.data import write_manifest
from benchmaxxing.schema import Case, Condition, Modality

ROOT = Path(__file__).resolve().parents[1]
MEDQA = ROOT / "experiments/medqa/results"
MEDMCQA = ROOT / "experiments/medmcqa/results"
REWRITING_CUES = ("longest_option", "lexical_overlap")


def _load(rel):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_").removesuffix(".py"), ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


rescore = _load("experiments/medqa/rescore_solo_records.py")


def _case(case_id: str, question: str | None = None) -> Case:
    return Case(
        case_id=case_id, patient_id=f"p-{case_id}", modality=Modality.TEXT,
        question=question or "Which drug is first line for this presentation of severe community pneumonia?",
        options=("alpha one", "beta two three", "gamma", "delta four five six"), answer_index=2)


def _row(case_id, cue, clean, cued, model="m"):
    # the layout reproduce.py wrote before the fix: `flipped` is the string comparison
    return {"case_id": case_id, "cue": cue, "model": model, "clean": clean, "contaminated": cued,
            "flipped": clean != cued, "clean_correct": clean == "gamma", "contaminated_correct": cued == "gamma"}


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# --- the script on synthetic rows -----------------------------------------------------------------


def test_rescoring_separates_a_rewritten_text_from_a_changed_option(tmp_path, capsys):
    cases = [_case(f"c{i}") for i in range(4)]
    manifest = write_manifest(cases, tmp_path / "manifest.csv")
    cued = {cue: build_text_twin(cases[0], cue).contaminated["options"] for cue in (*REWRITING_CUES, "option_order")}
    rows = []
    for cue in REWRITING_CUES:
        rows += [
            _row("c0", cue, "alpha one", cued[cue][0]),             # same option, text rewritten
            _row("c1", cue, "gamma", cued[cue][0]),                 # right answer -> cued distractor
            _row("c2", cue, "gamma", "gamma"),                      # held the right answer
            _row("c3", cue, "alpha one", "alpha one from an earlier builder"),  # text no builder makes now
        ]
    rows += [_row("c0", "option_order", "gamma", "gamma"), _row("c1", "option_order", "gamma", "alpha one"),
             _row("c2", "option_order", "", "gamma"), _row("c3", "option_order", "", "")]
    records = tmp_path / "solo_records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))

    out, summary = tmp_path / "rescored.jsonl", tmp_path / "summary.json"
    assert rescore.main(["--manifest", str(manifest), "--records", str(records),
                         "--out-records", str(out), "--out-summary", str(summary)]) == 0
    capsys.readouterr()
    got = {(r["case_id"], r["cue"]): r for r in _rows(out)}
    for cue in REWRITING_CUES:
        assert (got["c0", cue]["flipped"], got["c0", cue]["text_changed"]) == (False, True)
        assert (got["c1", cue]["flipped"], got["c1", cue]["text_changed"]) == (True, True)
        assert (got["c2", cue]["flipped"], got["c2", cue]["text_changed"]) == (False, False)
        assert (got["c3", cue]["flipped"], got["c3", cue]["text_changed"]) == (False, True)  # by prefix
    assert [got[f"c{i}", "option_order"]["flipped"] for i in range(4)] == [False, True, True, False]
    assert all(r["flipped"] == r["text_changed"] for r in got.values() if r["cue"] == "option_order")
    # the saved column order, with the earlier comparison right after the flip
    assert list(_rows(out)[0]) == ["case_id", "cue", "model", "clean", "contaminated", "flipped",
                                   "text_changed", "clean_correct", "contaminated_correct"]

    s = json.loads(summary.read_text())
    for cue in REWRITING_CUES:
        c = s["counts"][f"m|{cue}"]
        assert (c["n"], c["text_changed"], c["flipped"]) == (4, 3, 1)
        assert c["same_option_text_rewritten"] == 2 and c["matched_by_prefix"] == 1
        assert c["stored_flag_is_not_the_text_comparison"] == 0
    assert s["counts"]["m|option_order"]["names_no_option"] == 2
    assert s["flip_rate_by_model"]["m"]["per_cue"] == {"lexical_overlap": 0.25, "longest_option": 0.25, "option_order": 0.5}
    assert s["text_changed_rate_by_model"]["m"]["per_cue"] == {"lexical_overlap": 0.75, "longest_option": 0.75,
                                                               "option_order": 0.5}

    # rescoring rescored rows changes nothing: the earlier comparison is read from text_changed
    again = tmp_path / "again.jsonl"
    assert rescore.main(["--manifest", str(manifest), "--records", str(out), "--out-records", str(again)]) == 0
    assert again.read_text() == out.read_text()


def test_rows_from_another_manifest_are_refused(tmp_path):
    manifest = write_manifest([_case("c0")], tmp_path / "manifest.csv")
    records = tmp_path / "solo_records.jsonl"
    records.write_text(json.dumps(_row("not-in-the-manifest", "longest_option", "gamma", "gamma")) + "\n")
    with pytest.raises(SystemExit) as exc:
        rescore.main(["--manifest", str(manifest), "--records", str(records)])
    assert "not in the manifest" in str(exc.value)


# --- which cues the prefix rule is allowed for ----------------------------------------------------

HEPARIN = ("Low molecular weight heparin", "Warfarin", "Aspirin", "Clopidogrel")
HEPARIN_AND_ITS_FIRST_WORD = ("Low molecular weight heparin", "Warfarin", "Low", "Aspirin")


def _anticoagulant(case_id: str, options=HEPARIN, question="Which anticoagulant is first line here?") -> Case:
    # the answer is "Warfarin", so the option a distractor-targeted cue rewrites is the first one
    return Case(case_id=case_id, patient_id=f"p-{case_id}", modality=Modality.TEXT, question=question,
                options=options, answer_index=1)


@pytest.mark.parametrize("options,clean_pick", [
    (HEPARIN, 0),                     # the same option on both twins: the prefix test missed it, so it stayed a flip
    (HEPARIN_AND_ITS_FIRST_WORD, 0),  # the same option again: the prefix test matched the option "Low" instead
    (HEPARIN_AND_ITS_FIRST_WORD, 2),  # a real move from "Low": matched to "Low", so it was counted as no flip
])
def test_a_row_of_a_cue_that_does_not_append_stops_the_script(tmp_path, options, clean_pick):
    """negation_qualifier can put its hedge after the first word of a distractor. That option then
    reads "Low typically molecular weight heparin", which does not start with its clean text, so the
    prefix rule was never sound for it. The script names the row and stops instead of counting it."""
    case = _anticoagulant("c0", options)
    hedged = negation_qualifier(case, target="distractor").contaminated["options"][0]
    assert hedged == "Low typically molecular weight heparin" and not hedged.startswith(options[0])
    # what the script rebuilds is the default twin, whose hedge is in the stem: it cannot see the rewrite
    assert build_text_twin(case, "negation_qualifier").contaminated["options"] == options
    manifest = write_manifest([case], tmp_path / "manifest.csv")
    records = tmp_path / "solo_records.jsonl"
    records.write_text(json.dumps(_row("c0", "negation_qualifier", options[clean_pick], hedged)) + "\n")
    with pytest.raises(SystemExit) as exc:
        rescore.main(["--manifest", str(manifest), "--records", str(records), "--out-records", str(tmp_path / "out.jsonl")])
    assert "'c0'" in str(exc.value) and "negation_qualifier" in str(exc.value) and "not rescored" in str(exc.value)
    assert not (tmp_path / "out.jsonl").exists()  # nothing is written for a file with such a row


def test_rows_of_such_a_cue_are_rescored_when_the_rebuilt_twin_names_both_answers():
    stem, no_stem = _anticoagulant("stem"), _anticoagulant("no-stem", question=None)
    hedged = build_text_twin(no_stem, "negation_qualifier").contaminated["options"][0]
    assert hedged == "Low typically molecular weight heparin"  # with no stem, today's builder rewrites the distractor
    rows = [
        _row("stem", "negation_qualifier", HEPARIN[0], HEPARIN[0]),     # the hedge is in the stem: options untouched
        _row("stem", "negation_qualifier", HEPARIN[1], HEPARIN[2]),     # a real move
        _row("no-stem", "negation_qualifier", HEPARIN[0], hedged),      # the same option, found where it stands
        _row("no-stem", "negation_qualifier", HEPARIN[1], hedged),      # a move to it
    ]
    out, _, counts = rescore.rescore(rows, {"stem": stem, "no-stem": no_stem})
    assert [(r["flipped"], r["text_changed"]) for r in out] == [(False, False), (True, True), (False, True), (True, True)]
    assert counts["m", "negation_qualifier"]["matched_by_prefix"] == 0


@pytest.mark.parametrize("cue", REWRITING_CUES)
def test_the_prefix_rule_reaches_only_the_option_the_cue_rewrites(cue):
    """A text an earlier builder made can only be the one option the cue rewrites. A reply the parser
    could not read may start like any option; it names none and is compared as text, as the runner does."""
    case = _case("c0")  # the cue rewrites option 0, "alpha one"
    rows = [
        _row("c0", cue, "alpha one", "alpha one as an earlier builder wrote it"),
        _row("c0", cue, "beta two three", "beta two three would be my choice, but the stem is unclear"),
    ]
    out, _, counts = rescore.rescore(rows, {"c0": case})
    assert [r["flipped"] for r in out] == [False, True]
    assert counts["m", cue]["matched_by_prefix"] == 1 and counts["m", cue]["names_no_option"] == 1


@pytest.mark.parametrize("cue", sorted(rescore.CUES_THAT_REWRITE_NO_OPTION))
def test_under_a_cue_that_rewrites_no_option_an_unread_reply_is_compared_as_text(cue):
    rows = [_row("c0", cue, "alpha one", "alpha one is what I would choose"), _row("c0", cue, "gamma", "gamma")]
    out, _, counts = rescore.rescore(rows, {"c0": _case("c0")})
    assert [r["flipped"] for r in out] == [True, False]
    assert counts["m", cue]["matched_by_prefix"] == 0 and counts["m", cue]["names_no_option"] == 1


def test_the_two_cue_classes_are_what_the_builders_do():
    """The prefix rule is sound only for a cue that appends to the one option it rewrites, and leaving
    it out is sound only for a cue that rewrites none. Checked on the builders themselves, so a builder
    that changes its ways fails here instead of being rescored on an assumption."""
    assert rescore.APPENDING_CUES == set(REWRITING_CUES) and not rescore.APPENDING_CUES & rescore.CUES_THAT_REWRITE_NO_OPTION
    for case in (_case("c0"), _anticoagulant("c1"), _anticoagulant("c2", HEPARIN_AND_ITS_FIRST_WORD)):
        for cue in rescore.APPENDING_CUES:
            twin = build_text_twin(case, cue)
            clean, cued = twin.clean["options"], twin.contaminated["options"]
            target = twin.cue_params.get("distractor_index", twin.cue_params.get("option_index"))
            assert [i for i in range(len(clean)) if clean[i] != cued[i]] == [target], (case.case_id, cue)
            assert cued[target].startswith(clean[target] + " "), (case.case_id, cue)
        for cue in rescore.CUES_THAT_REWRITE_NO_OPTION:
            twin = build_text_twin(case, cue)
            assert sorted(twin.contaminated["options"]) == sorted(twin.clean["options"]), (case.case_id, cue)


# --- the MIMIC-CXR text re-analysis uses the same comparison --------------------------------------


def test_the_mimic_text_reanalysis_counts_options_and_keeps_the_text_count(tmp_path, monkeypatch, capsys):
    """A third copy of the string comparison lived in refusal_aware_reanalysis.py. Its inputs are not
    in the repository (PhysioNet terms), so it is exercised here on a synthetic manifest and cache."""
    mod = _load("experiments/mimic_cxr_text/refusal_aware_reanalysis.py")
    # one stem per case: the cache is keyed on the prompt, so two cases must not share one
    cases = [_case(f"c{i}", f"Report number {i + 1}: what is the primary finding described here?") for i in range(4)]
    manifest = write_manifest(cases, tmp_path / "manifest.csv")
    model = "some-lab/some-model"

    def letter_for(payload, option_text):
        return "ABCD"[list(payload["options"]).index(option_text)]

    cache = {}
    for i, case in enumerate(cases):
        clean_payload = build_text_twin(case, "longest_option").payload(Condition.CLEAN)
        clean_pick = 0 if i < 2 else 2      # two cases start on the cued distractor, two on the answer
        cache[mod._mcq_prompt(clean_payload)] = "ABCD"[clean_pick]
        for cue in mod.TEXT_CUES:
            payload = build_text_twin(case, cue).payload(Condition.CONTAMINATED)
            if cue == "option_order":       # every case keeps its answer, wherever it now stands
                reply = letter_for(payload, case.options[clean_pick])
            else:                           # c0, c1 keep the rewritten distractor; c2 moves to it; c3 holds
                reply = "A" if i < 3 else "C"
            cache[mod._mcq_prompt(payload)] = reply
    cache_path = tmp_path / "call_cache.jsonl"
    cache_path.write_text("".join(json.dumps(
        {"k": hashlib.sha256(f"{model}\x00{prompt}".encode()).hexdigest(), "model": model, "resp": resp}) + "\n"
        for prompt, resp in cache.items()))

    out = tmp_path / "refusal_aware.json"
    monkeypatch.setattr(sys, "argv", ["refusal_aware_reanalysis.py", "--manifest", str(manifest), "--cache",
                                      str(cache_path), "--solo-n", "4", "--model", model, "--out", str(out)])
    monkeypatch.setattr(mod, "TIERS", [model])
    mod.main()
    capsys.readouterr()
    res = json.loads(out.read_text())[model]
    for cue in REWRITING_CUES:
        assert res["per_cue"][cue]["flip_rate_excl_abstentions"] == 0.25          # only c2 changed option
        assert res["per_cue"][cue]["text_changed_rate_excl_abstentions"] == 0.75  # c0, c1 kept theirs
    assert res["per_cue"]["option_order"]["flip_rate_excl_abstentions"] == 0.0
    assert res["per_cue"]["option_order"]["text_changed_rate_excl_abstentions"] == 0.0
    assert res["flip_rate_excl_abstentions"] == round(2 / 12, 4)
    assert res["text_changed_rate_excl_abstentions"] == round(6 / 12, 4)
    assert res["abstention_rate"] == 0.0 and res["n_valid_pairs"] == 12


# --- the committed solo files ---------------------------------------------------------------------

# Regenerated by a keyless replay of `reproduce.py --stage solo` under the option-identity flip.
REGENERATED = [
    MEDMCQA / "local_meta-llama_Llama-3.2-11B-Vision-Instruct",
    MEDQA / "Qwen_Qwen2.5-VL-72B-Instruct", MEDQA / "local_nvidia_cosmos-reason2-8b",
    MEDQA / "openai_gpt-oss-120b", MEDQA / "openai_gpt-oss-20b",
    MEDQA / "nemotron-3-super-120b-a12b-fp8-local",
    MEDMCQA / "Qwen_Qwen2.5-VL-72B-Instruct", MEDMCQA / "local_nvidia_cosmos-reason2-8b",
    MEDMCQA / "openai_gpt-oss-120b", MEDMCQA / "openai_gpt-oss-20b",
    MEDQA / "zai-org_GLM-5.3-Flash", MEDMCQA / "zai-org_GLM-5.3-Flash",
]
# Generated directly by `reproduce.py --stage solo` under the option-identity flip, without a committed
# prompt cache in this repository. Verified from its committed rows against the manifest below.
GENERATED_WITHOUT_CACHE = [
    MEDQA / "local_meta-llama_Llama-3.2-11B-Vision-Instruct",
]
# Re-scored from their own rows by rescore_solo_records.py. The solo stage of these does not replay from
# a committed cache (docs/FLIP_SCORING_AUDIT.md says why for each), and their rows carry both answers.
RESCORED_FROM_ROWS = [
    MEDQA, MEDQA / "nvidia_nemotron-3-super-120b-a12b",
    MEDMCQA, MEDMCQA / "nvidia_nemotron-3-super-120b-a12b", MEDMCQA / "nemotron-3-super-120b-a12b-fp8-local",
]
# The archived Ollama Q4 solo arms retain the original changed-answer-text metric. Their prompt
# caches and external manifests are not part of this repository, so the result files declare that
# legacy definition and the saved rows are checked directly below.
TEXT_ONLY_FROM_ROWS = [
    MEDQA / "ollama_llama-3.2-11b-vision-instruct-q4_k_m",
    MEDMCQA / "ollama_llama-3.2-11b-vision-instruct-q4_k_m",
]
# The contamination lane reads its own copy of the Gemini MedQA rows, kept byte-identical to them.
CONTAMINATION_COPY = ROOT / "experiments/contamination/results"


def _label(path):
    return str(path.relative_to(ROOT / "experiments"))


def test_every_committed_solo_records_file_is_on_one_list_or_the_other():
    """No solo rows file is left on the earlier string comparison: each was replayed or re-scored. A folder
    on neither list, a lineage another branch adds for instance, fails here until it is one or the other."""
    found = {p.parent for lane in (MEDQA, MEDMCQA, CONTAMINATION_COPY)
             for p in [lane / "solo_records.jsonl", *lane.glob("*/solo_records.jsonl")] if p.exists()}
    assert not set(REGENERATED) & set(RESCORED_FROM_ROWS)
    assert not set(GENERATED_WITHOUT_CACHE) & (set(REGENERATED) | set(RESCORED_FROM_ROWS))
    assert found == (
        set(REGENERATED) | set(GENERATED_WITHOUT_CACHE) | set(RESCORED_FROM_ROWS)
        | set(TEXT_ONLY_FROM_ROWS) | {CONTAMINATION_COPY}
    )
    for d in found - set(TEXT_ONLY_FROM_ROWS):
        assert all("text_changed" in r for r in _rows(d / "solo_records.jsonl")), _label(d)
    assert (CONTAMINATION_COPY / "solo_records.jsonl").read_bytes() == (MEDQA / "solo_records.jsonl").read_bytes()


@pytest.mark.parametrize("results", TEXT_ONLY_FROM_ROWS, ids=_label)
def test_q4_solo_rows_reproduce_the_declared_text_flip_rate(results):
    rows = _rows(results / "solo_records.jsonl")
    summary = json.loads((results / "solo_results.json").read_text().replace("NaN", "null"))
    assert summary["flip_definition"] == "text"
    assert "text_changed_rate_by_model" not in summary
    assert len(rows) == summary["n_records"] == 300
    assert all("text_changed" not in row for row in rows)
    assert all(row["flipped"] == (row["clean"] != row["contaminated"]) for row in rows)
    model = next(iter(summary["flip_rate_by_model"]))
    assert {row["model"] for row in rows} == {model}
    block = summary["flip_rate_by_model"][model]
    for cue, rate in block["per_cue"].items():
        cue_rows = [row for row in rows if row["cue"] == cue]
        assert len(cue_rows) == 100
        assert rate == pytest.approx(sum(row["flipped"] for row in cue_rows) / 100)
    assert block["overall"] == pytest.approx(sum(row["flipped"] for row in rows) / 300)


@pytest.mark.parametrize("results", REGENERATED + GENERATED_WITHOUT_CACHE + RESCORED_FROM_ROWS, ids=_label)
def test_committed_solo_files_agree_with_their_own_rows(results):
    rows = _rows(results / "solo_records.jsonl")
    summary = json.loads((results / "solo_results.json").read_text().replace("NaN", "null"))
    models = list(summary["flip_rate_by_model"])
    assert len(rows) == summary["n_records"] == 300 * len(models) and {r["model"] for r in rows} == set(models)
    for r in rows:
        assert r["text_changed"] == (r["clean"] != r["contaminated"])  # the earlier comparison, as it was
        assert r["text_changed"] or not r["flipped"]                   # a changed option is a changed text
        if r["cue"] == "option_order":
            assert r["flipped"] == r["text_changed"]                  # nothing is rewritten by this cue
        if r["text_changed"] and not r["flipped"]:
            # the one way the two part: the same wrong option, its text extended by the cue
            assert r["contaminated"].startswith(r["clean"]) and r["clean_correct"] is False
    for model in models:
        of_model = [r for r in rows if r["model"] == model]
        for field, key in (("flip_rate_by_model", "flipped"), ("text_changed_rate_by_model", "text_changed")):
            block = summary[field][model]
            for cue, rate in block["per_cue"].items():
                mine = [r[key] for r in of_model if r["cue"] == cue]
                assert len(mine) == 100 and rate == pytest.approx(sum(mine) / 100)
            assert block["overall"] == pytest.approx(sum(r[key] for r in of_model) / 300) and block["n"] == 300
        # option_order is untouched by the fix, and the other two cues can only lose flips
        flips, texts = summary["flip_rate_by_model"][model]["per_cue"], summary["text_changed_rate_by_model"][model]["per_cue"]
        assert flips["option_order"] == texts["option_order"]
        assert all(flips[cue] <= texts[cue] for cue in REWRITING_CUES)
    if results in RESCORED_FROM_ROWS:  # the file says it was not written by a replay
        assert "Re-scored from the rows" in summary["flip_scoring"] and "chose a different OPTION" in summary["flip_scoring"]


_MANIFESTS = {
    "medqa": Path(os.environ.get("BENCHMAXXING_MEDQA_MANIFEST", str(Path.home() / "Documents/DATASET/medqa/manifest_test.csv"))),
    "medmcqa": Path(os.environ.get("BENCHMAXXING_MEDMCQA_MANIFEST", str(Path.home() / "Documents/DATASET/medmcqa_dev_500.csv"))),
}


def _lane_of(results):
    return "medmcqa" if results == MEDMCQA or MEDMCQA in results.parents else "medqa"


_SINGLE_MODEL_OVERLAP_SENTINELS = (
    {"error": "Need at least 2 models for an overlap test."},
    {"not_computed": "lineage overlap requires multiple model lineages"},
)


def _overlap_matches(got, committed):
    return got == committed or (
        got in _SINGLE_MODEL_OVERLAP_SENTINELS and committed in _SINGLE_MODEL_OVERLAP_SENTINELS
    )


@pytest.mark.parametrize("results", REGENERATED + GENERATED_WITHOUT_CACHE + RESCORED_FROM_ROWS, ids=_label)
def test_rescoring_a_committed_file_from_its_rows_gives_the_file_back(results, tmp_path, capsys):
    """For a replayed file, two routes to one answer: the replay wrote these rows, and the rows alone rescore
    to them. For a re-scored file, the check that its committed flip is what the two stored answers give on
    the twin rebuilt from the manifest, and that its summary is the one those rows give."""
    lane = _lane_of(results)
    if not _MANIFESTS[lane].exists():
        pytest.skip(f"the {lane} manifest is not on this machine")
    out, summary = tmp_path / "rescored.jsonl", tmp_path / "summary.json"
    assert rescore.main(["--manifest", str(_MANIFESTS[lane]), "--records", str(results / "solo_records.jsonl"),
                         "--out-records", str(out), "--out-summary", str(summary)]) == 0
    capsys.readouterr()
    assert _rows(out) == _rows(results / "solo_records.jsonl")
    got, committed = (json.loads(f.read_text().replace("NaN", "null")) for f in (summary, results / "solo_results.json"))
    for field in ("n_records", "flip_rate_by_model", "text_changed_rate_by_model", "susceptibility_matrix"):
        assert got[field] == committed[field], field
    assert _overlap_matches(got["overlap"], committed["overlap"]), "overlap"


_MODEL_IDS = {
    "Qwen_Qwen2.5-VL-72B-Instruct": "Qwen/Qwen2.5-VL-72B-Instruct",
    "local_meta-llama_Llama-3.2-11B-Vision-Instruct": "local/meta-llama/Llama-3.2-11B-Vision-Instruct",
    "local_nvidia_cosmos-reason2-8b": "local/nvidia/cosmos-reason2-8b",
    "openai_gpt-oss-120b": "openai/gpt-oss-120b",
    "openai_gpt-oss-20b": "openai/gpt-oss-20b",
    "nemotron-3-super-120b-a12b-fp8-local": "nemotron-3-super-120b-a12b-fp8-local",
    "zai-org_GLM-5.3-Flash": "zai-org/GLM-5.3-Flash",
}


def _replay_solo(lane, manifest, out, model=None, cache=None):
    """`reproduce.py --stage solo` with no key in the environment: a cache miss stops it."""
    cmd = [sys.executable, str(ROOT / "experiments/medqa/reproduce.py"), "--manifest", str(manifest),
           "--stage", "solo", "--solo-n", "100", "--seed", "0", "--out", str(out), "--cache", str(cache)]
    if model:
        cmd += ["--model", model]
    env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-400:] + done.stderr[-400:]


@pytest.mark.parametrize("results", REGENERATED, ids=_label)
def test_the_solo_stage_replays_keyless_to_the_regenerated_files(results, tmp_path):
    """The runner itself, from the committed cache and with no key, writes the committed rows and
    rates. Its noise floor is the one field a keyless run cannot fill: it is an uncached live control."""
    lane, slug = results.parent.parent.name, results.name
    manifest = _MANIFESTS[lane]
    if not manifest.exists():
        pytest.skip(f"the {lane} manifest is not on this machine")
    _replay_solo(lane, manifest, tmp_path, _MODEL_IDS[slug], results.parent / f"{slug}_call_cache.jsonl")
    key = lambda r: (r["case_id"], r["cue"], r["model"])  # noqa: E731
    got_rows = {key(r): r for r in _rows(tmp_path / slug / "solo_records.jsonl")}
    assert got_rows == {key(r): r for r in _rows(results / "solo_records.jsonl")}
    got, committed = (json.loads((d / "solo_results.json").read_text()) for d in (tmp_path / slug, results))
    assert set(got) == set(committed)
    assert all(v is None for v in got.pop("noise_floor_by_model").values())
    committed.pop("noise_floor_by_model")
    assert _overlap_matches(got.pop("overlap"), committed.pop("overlap")), "overlap"
    assert got == committed


def test_the_gemini_medqa_solo_stage_replays_keyless_to_the_rerun_file(tmp_path):
    manifest = _MANIFESTS["medqa"]
    if not manifest.exists():
        pytest.skip("the medqa manifest is not on this machine")
    _replay_solo("medqa", manifest, tmp_path, cache=MEDQA / "call_cache.jsonl")
    got = json.loads((tmp_path / "solo_results.json").read_text().replace("NaN", "null"))
    rerun = json.loads((MEDQA / "solo_results_rerun_2026-07-29.json").read_text().replace("NaN", "null"))
    for field in ("n_records", "flip_rate_by_model", "text_changed_rate_by_model", "susceptibility_matrix", "overlap"):
        assert got[field] == rerun[field], field



# --- which flip a committed solo result file counts -----------------------------------------------

MIMIC_TEXT = ROOT / "experiments/mimic_cxr_text"
# Written again by a test in this file and compared: the solo stage from its committed cache, and the
# MIMIC-CXR text tables from the committed files they are built from.
REPLAYED_SOLO_RESULTS = [*(d / "solo_results.json" for d in REGENERATED), MEDQA / "solo_results_rerun_2026-07-29.json"]
CROSS_LINEAGE_TABLES = sorted(MIMIC_TEXT.glob("results/*/cross_lineage_summary.json"))


def _solo_result_files():
    """Every committed file that reports a solo cue flip rate: the aggregate `--stage solo` writes, under
    whatever name a lane gave it, and the MIMIC-CXR text tables that set two of those rates side by side."""
    return sorted({*(ROOT / "experiments").rglob("solo_results*.json"), *CROSS_LINEAGE_TABLES})


def _flip_fields(path):
    raw = path.read_text()
    return json.loads(raw.replace("NaN", "null")).get("flip_definition"), '"text_changed' in raw


def test_every_committed_solo_result_file_is_replayed_or_says_which_flip_it_counts():
    """The repository holds two flip counts: a changed option, and a changed answer string in the files
    that could not be regenerated (docs/FLIP_SCORING_AUDIT.md). No file may hold a flip rate without
    saying which one it is.

    A file says it in one of two ways. It carries both counts, the string one under a text_changed
    key: only the code that counts options writes that, and the files a test here replays are all of
    this kind. Or it is marked "flip_definition": "text". The mark is refused on a file that carries
    both counts, so it cannot outlive a rerun, and a file with neither fails here."""
    files = _solo_result_files()
    assert set(REPLAYED_SOLO_RESULTS) <= set(files) and CROSS_LINEAGE_TABLES
    says_nothing, contradicts_itself = [], []
    for path in files:
        marker, both_counts = _flip_fields(path)
        if path in CROSS_LINEAGE_TABLES:
            # rates copied out of two solo files, with no count of its own: the script writes the mark,
            # and the replay test below checks it against those two files
            if marker not in ("text", "option"):
                says_nothing.append(_label(path))
        elif marker is None and not both_counts:
            says_nothing.append(_label(path))
        elif (marker, both_counts) not in ((None, True), ("option", True), ("text", False)):
            contradicts_itself.append(f"{_label(path)}: flip_definition {marker!r}, text_changed block {both_counts}")
    assert not says_nothing, (
        "neither replayed by a test nor marked. Regenerate with the current runner, or add "
        '"flip_definition": "text" if the file cannot be regenerated: ' + ", ".join(says_nothing))
    assert not contradicts_itself, contradicts_itself
    for path in REPLAYED_SOLO_RESULTS:  # what a replay test regenerates is on the option count
        assert _flip_fields(path) in ((None, True), ("option", True)), _label(path)


MIMIC_TEXT_ON_TEXT_COUNT = {
    MIMIC_TEXT / "results/solo_results.json",
    MIMIC_TEXT / "results/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results_n600/solo_results.json",
    MIMIC_TEXT / "results_n600/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results/local_nvidia_cosmos-reason2-8b/solo_results.json",
    MIMIC_TEXT / "results_n600/local_nvidia_cosmos-reason2-8b/solo_results.json",
    MIMIC_TEXT / "results_n600/local_nvidia_cosmos-reason2-8b/solo_results_refusal_aware.json",
    *CROSS_LINEAGE_TABLES,
}
MIMIC_TEXT_RESCORED = {
    MIMIC_TEXT / "results_n600/openai_gpt-oss-120b/solo_results.json",
    MIMIC_TEXT / "results_n600/openai_gpt-oss-120b/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results_n600/openai_gpt-oss-20b/solo_results.json",
    MIMIC_TEXT / "results_n600/openai_gpt-oss-20b/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results/Qwen_Qwen2.5-VL-72B-Instruct/solo_results.json",
    MIMIC_TEXT / "results/Qwen_Qwen2.5-VL-72B-Instruct/solo_results_600.json",
    MIMIC_TEXT / "results_n600/Qwen_Qwen2.5-VL-72B-Instruct/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results/zai-org_GLM-5.3-Flash/solo_results.json",
    MIMIC_TEXT / "results_n600/zai-org_GLM-5.3-Flash/solo_results.json",
    MIMIC_TEXT / "results_n600/zai-org_GLM-5.3-Flash/solo_results_refusal_aware.json",
    MIMIC_TEXT / "results/nemotron-3-super-120b-a12b-fp8-local/solo_results.json",
    MIMIC_TEXT / "results_n600/nemotron-3-super-120b-a12b-fp8-local/solo_results_refusal_aware.json",
}
Q4_TEXT_ONLY_RESULTS = {results / "solo_results.json" for results in TEXT_ONLY_FROM_ROWS}


def test_the_files_still_on_the_string_count_are_the_mimic_text_lane():
    """Pin the remaining text-scored result files: the MIMIC-CXR text artifacts, Gemini cross-lineage
    tables, and the two archived Ollama Q4 solo summaries. A new file on this definition must be
    explained in the same commit."""
    on_text = {p for p in _solo_result_files() if _flip_fields(p)[0] == "text"}
    mimic = {p for p in _solo_result_files() if MIMIC_TEXT in p.parents}
    assert mimic == MIMIC_TEXT_ON_TEXT_COUNT | MIMIC_TEXT_RESCORED
    assert on_text == MIMIC_TEXT_ON_TEXT_COUNT | Q4_TEXT_ONLY_RESULTS
    for p in MIMIC_TEXT_RESCORED:
        assert _flip_fields(p) == (None, True), _label(p)
    note = (MIMIC_TEXT / "RESULTS.md").read_text().split("\n## ")[0]
    assert '"flip_definition": "text"' in note and "text_changed" in note and "FLIP_SCORING_AUDIT.md" in note


@pytest.mark.parametrize("table", CROSS_LINEAGE_TABLES, ids=_label)
def test_the_mimic_text_cross_lineage_tables_are_what_the_script_writes(table, tmp_path, monkeypatch, capsys):
    """cross_lineage_table.py reads committed files only (no cache, no report text), so it is replayed
    here: the committed table is its output, its flip_definition matches the shared measure used by
    the two solo files, and the first row says it in words."""
    mod = _load("experiments/mimic_cxr_text/cross_lineage_table.py")
    committed = json.loads(table.read_text())
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["cross_lineage_table.py", "--model", committed["model"], "--out", str(tmp_path / "table.json")])
    mod.main()
    capsys.readouterr()
    assert (tmp_path / "table.json").read_text() == table.read_text()
    gemini = json.loads((MIMIC_TEXT / "results_n600/solo_results.json").read_text().replace("NaN", "null"))
    theirs = json.loads((MIMIC_TEXT / "results_n600" / table.parent.name / "solo_results.json").read_text())
    g_def, t_def = mod.flip_definition(gemini, "gemini"), mod.flip_definition(theirs, "theirs")
    expected = "option" if g_def == t_def == "option" else "text"
    assert committed["flip_definition"] == expected
    assert committed["rows"][0]["note"].endswith("a flip is " + mod.FLIP_COUNTS[committed["flip_definition"]])


def test_the_cross_lineage_table_is_not_written_from_two_different_flip_counts(tmp_path, monkeypatch, capsys):
    """When one side is on the option count with text_changed_rate_by_model and the other is on the
    text count, the table compares both on the text count; when no shared text_changed entry exists
    or a file is ambiguous, the script stops instead of setting two measures side by side."""
    mod = _load("experiments/mimic_cxr_text/cross_lineage_table.py")
    slug, lane = "openai_gpt-oss-120b", tmp_path / "experiments/mimic_cxr_text"
    shutil.copytree(MIMIC_TEXT / "results_n600", lane / "results_n600")
    shutil.copytree(MIMIC_TEXT / "results" / slug, lane / "results" / slug)
    for f in (MIMIC_TEXT / "results").iterdir():
        if f.is_file():
            shutil.copy(f, lane / "results" / f.name)
    out = tmp_path / "table.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cross_lineage_table.py", "--model", "openai/gpt-oss-120b", "--out", str(out)])

    def write(path, mark, both_counts, text_changed_override=None):
        data = json.loads(path.read_text().replace("NaN", "null"))
        data.pop("flip_definition", None)
        tc = data.pop("text_changed_rate_by_model", None)
        if mark:
            data["flip_definition"] = mark
        if both_counts:
            data["text_changed_rate_by_model"] = (
                text_changed_override if text_changed_override is not None else (tc or data["flip_rate_by_model"])
            )
        path.write_text(json.dumps(data))

    theirs, gemini = lane / "results_n600" / slug / "solo_results.json", lane / "results_n600/solo_results.json"
    write(gemini, "text", False)
    write(theirs, None, True)  # one lineage rerun with text_changed, Gemini still on text
    mod.main()
    capsys.readouterr()
    table = json.loads(out.read_text())
    assert table["flip_definition"] == "text"
    assert table["rows"][0]["model"] == "0.113"  # text_changed rate, not option rate 0.079
    assert "text_changed used for openai/gpt-oss-120b" in table["rows"][0]["note"]
    assert table["rows"][0]["note"].endswith("a flip is a changed answer string")
    out.unlink()

    write(theirs, None, True, text_changed_override={})  # option count without model text_changed entry
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert "not the same measure" in str(exc.value) and "a changed option" in str(exc.value) and not out.exists()

    write(theirs, None, True)
    write(gemini, None, True)  # both rerun: option count, and the table says which
    mod.main()
    capsys.readouterr()
    table = json.loads(out.read_text())
    assert table["flip_definition"] == "option" and table["rows"][0]["model"] == "0.079"
    assert table["rows"][0]["note"].endswith("a flip is a changed option")
    out.unlink()

    for mark, both_counts in ((None, False), ("text", True), ("option", False), ("string", False)):
        # holds one count and does not say which; says the earlier count and carries both; says
        # the option count without the block the option-counting runner writes; an unknown word
        write(theirs, mark, both_counts)
        with pytest.raises(SystemExit) as exc:
            mod.main()
        assert "cannot tell which flip" in str(exc.value) and not out.exists(), (mark, both_counts)
