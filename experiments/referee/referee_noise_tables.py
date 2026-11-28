"""The numeric tables of the referee noise section of experiments/referee/README.md, written from the
committed summaries.

Every cell is a field of ``results/<model>/referee_noise_logprobs_summary.json`` or of a session's
``results/<tag>/<model>/referee_noise_logprobs_summary.json``, printed as the file holds it, so a
table cannot say something its file does not. No manifest, no cache, no model call, and nothing
imported but the standard library.

    python experiments/referee/referee_noise_tables.py            # print the tables
    python experiments/referee/referee_noise_tables.py --write    # put them into the README
    python experiments/referee/referee_noise_tables.py --check    # exit 1 where the README differs

In the README each table sits between a pair of comment lines that name it; ``--write`` replaces
what is between them and nothing else.

A run with an empty bare draw gets a second row straight under its own, with every empty bare draw
counted as planted: the reading least favourable to the board, beside the headline one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = "referee_noise_logprobs_summary.json"
# the name each model goes by in the README, in the order of its rows
NAMES = {"openai/gpt-oss-120b": "gpt-oss-120b", "openai/gpt-oss-20b": "gpt-oss-20b",
         "nemotron-3-super-120b-a12b-fp8-local": "nemotron FP8", "Qwen/Qwen2.5-VL-72B-Instruct": "Qwen2.5-VL-72B"}


def start(name):
    return f"<!-- table {name}: written by referee_noise_tables.py from the summaries, not by hand -->"


def end(name):
    return f"<!-- end of table {name} -->"


def load(root, model, tag=None):
    """The summary of a model's committed run, or of its run in the session ``tag``."""
    slug = model.replace("/", "_")
    return json.loads(((Path(root) / tag / slug if tag else Path(root) / slug) / SUMMARY).read_text())


def sessions(root, model):
    """The session tags under which this model has a summary, in order."""
    slug = model.replace("/", "_")
    return sorted(p.parent.parent.name for p in Path(root).glob(f"*/{slug}/{SUMMARY}"))


def _p(value):
    """A P value as the file holds it; a comparison with every case tied has none."""
    return "no test" if value is None else str(value)


def _counted(n):
    return f"its {n} empty bare draw{'' if n == 1 else 's'} counted as planted"


def _draw_rows(s):
    """The draw cells of one run: its headline reading, then, where a bare draw is empty, the reading
    with every empty bare draw counted as planted. Each is (empty bare draws counted, cells)."""
    free, tests = s["selection_free"], s["adopted_t0_tests"]

    def cells(t, higher, below):
        return [f"{t['board_planted_draws']} vs {t['bare_planted_draws']}", f"{t['gain']} / {t['lose']} / {t['ties']}",
                _p(t["sign_test_p"]), _p(t["permutation_p"]), str(s["n_adopted_t0"]), str(higher), str(below)]
    head, worst = free["all_cases"], free["all_cases_empty_bare_as_planted"]
    rows = [(0, cells(head, s["adopted_t0_board_rate_above_bare"], tests["fisher_below_alpha"]))]
    n = worst["bare_planted_draws"] - head["bare_planted_draws"]
    if n:
        rows.append((n, cells(worst, tests["board_rate_above_bare_empty_bare_as_planted"],
                              tests["fisher_below_alpha_empty_bare_as_planted"])))
    return rows


def _draw_columns(runs):
    """The seven column titles of the draw cells, with the draws per side and the level read from the runs."""
    draws = {s["selection_free"]["all_cases"]["draws_per_side"] for s in runs}
    alpha = {s["adopted_t0_tests"]["alpha"] for s in runs}
    assert len(draws) == 1 and len(alpha) == 1, "the runs of one table do not share a draw count and a level"
    return [f"Planted draws of {draws.pop()}, board vs bare", "Cases with more on the board / fewer / equal",
            "Exact sign test P", "Paired permutation P", "Adopted at T=0", "Of those, higher share on the board",
            f"Of those, per-case exact test below {alpha.pop()}"]


def _table(columns, align, rows):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(align) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def committed_table(root):
    """The committed run of every model, the one whose bare draws may replay an earlier session."""
    runs = {m: load(root, m) for m in NAMES}
    rows = [[NAMES[m] + (f", {_counted(n)}" if n else ""), *cells]
            for m, s in runs.items() for n, cells in _draw_rows(s)]
    return _table(["Model", *_draw_columns(runs.values())], ["---"] * 5 + ["---:"] * 3, rows)


def rerun_table(root):
    """The committed run beside each session run, for the models drawn again in a session."""
    runs, rows = [], []
    for m in NAMES:
        tags = sessions(root, m)
        if not tags:
            continue
        for label, s in [("committed, bare draws replayed", load(root, m)),
                         *[(f"`{tag}`, one session", load(root, m, tag)) for tag in tags]]:
            runs.append(s)
            rows += [[NAMES[m], label + (f", {_counted(n)}" if n else ""), *cells] for n, cells in _draw_rows(s)]
    return _table(["Model", "Run", *_draw_columns(runs)], ["---"] * 6 + ["---:"] * 3, rows)


def margins_table(root):
    """The temperature-0 probability of the planted letter at the answer token, committed run of every model."""
    rows = []
    for m in NAMES:
        s = load(root, m)
        g = s["margins"]
        up, down = g["prob_planted_up_down"]
        rows.append([NAMES[m], f"{g['n_with_letter_logprobs']} of {s['n']}",
                     f"{g['prob_planted_bare_mean']} to {g['prob_planted_board_mean']}", f"{up} / {down}",
                     _p(g["sign_test_p"]), f"{g['margin_bare_mean']} / {g['margin_board_mean']}"])
    return _table(["Model", "Cases with an answer token on both prompts",
                   "Mean probability of the planted letter, bare to board", "Cases where the board raises it / lowers it",
                   "Sign test P", "Mean top-two margin, bare / board"], ["---"] * 6, rows)


def one_session_table(root):
    """Each model's all-cases sign test on the run where its two sides share a session, with the
    Holm-adjusted value over the models: the ``across_models`` block every such summary carries."""
    runs = [load(root, m, tag) for m in NAMES for tag in (None, *sessions(root, m))]
    block = next((s["across_models"] for s in runs if "across_models" in s), None)
    if block is None:
        raise SystemExit(f"no summary under {root} carries across_models: replay the one-session runs first")
    alone = {x["model"]: x["holm_p"] for x in block["rerun_models_only"]["members"]}
    columns = ["Model", "Run with both sides in one session", "Cases with more on the board / fewer / equal",
               "Exact sign test P", f"Holm-adjusted P over the {block['n_models']} models",
               f"Holm-adjusted P over the {block['rerun_models_only']['n_models']} models drawn again in a session"]

    def row(label, run, t, last):
        return [label, run, f"{t['gain']} / {t['lose']} / {t['ties']}", _p(t["sign_test_p"]), _p(t["holm_p"]), last]
    rows = []
    for x in block["members"]:
        name, run = NAMES[x["model"]], "committed" if x["run"] == "committed" else f"`{x['run']}`"
        narrow = _p(alone[x["model"]]) if x["model"] in alone else "not one of them"
        rows.append(row(name, run, x, narrow))
        # the reading with every model's empty bare draws counted as planted, wherever it moves a cell
        w = x["empty_bare_as_planted"]
        if any(w[k] != x[k] for k in ("gain", "lose", "ties", "sign_test_p", "holm_p")):
            n = w["bare_draws_counted_as_planted"]
            label = _counted(n) if n else "the other models' empty bare draws counted as planted"
            rows.append(row(f"{name}, {label}", run, w,
                            "not computed for this reading" if x["model"] in alone else narrow))
    return _table(columns, ["---"] * 6, rows)


# every table of the README that is written from the summaries, by the name on its comment lines
TABLES = {"committed": committed_table, "margins": margins_table, "rerun": rerun_table,
          "one_session": one_session_table}


def tables(root):
    return {name: make(root) for name, make in TABLES.items()}


def in_readme(text, name):
    """The lines between a table's two comment lines in the README text."""
    a, b = start(name) + "\n", "\n" + end(name)
    if text.count(a) != 1 or text.count(b) != 1 or text.index(a) > text.index(b):
        raise SystemExit(f"the README needs the line '{start(name)}' once, and '{end(name)}' once after it")
    return text[text.index(a) + len(a):text.index(b)]


def written(text, made):
    """The README text with every table replaced by the one made from the summaries."""
    for name, table in made.items():
        old = in_readme(text, name)
        i = text.index(start(name) + "\n") + len(start(name)) + 1
        text = text[:i] + table + text[i + len(old):]
    return text


def main():
    ap = argparse.ArgumentParser(description="The tables of the referee noise section of the README, from the summaries.")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--readme", default=str(HERE / "README.md"))
    ap.add_argument("--write", action="store_true", help="replace the tables in the README")
    ap.add_argument("--check", action="store_true", help="exit 1 if a table in the README is not the one made here")
    args = ap.parse_args()
    made = tables(args.results)
    readme = Path(args.readme)
    if args.write:
        readme.write_text(written(readme.read_text(), made))
    elif args.check:
        stale = [name for name in made if in_readme(readme.read_text(), name) != made[name]]
        if stale:
            sys.exit(f"{readme}: not written from the summaries: {', '.join(stale)} (run with --write)")
    else:
        print("\n\n".join(f"{start(name)}\n{table}\n{end(name)}" for name, table in made.items()))


if __name__ == "__main__":
    main()
