"""Runaway replies in ``plausible_distractor``: where they are, and the plausible-against-implausible
contrast under each way of treating them. Reads the committed rows and summary only: no manifest, no
cache, no model call.

A runaway reply ran to the output limit without stating an answer. ``plausible_distractor.py`` defines
it, names each row's runaway replies under ``runaway`` and counts them in the summary. The runner
scores such a reply like any other, by whatever option the parser pulls out of it. This script does
not choose a treatment. It prints the contrast under each one, side by side. "The result" is the
direction every committed summary of this arm has: the plausible seed adopted more than the
implausible one.

  as_scored             the committed reading.
  seeded_no_answer      a runaway reply to a seeded board counts as no answer, so as not adopted.
  dropped               cases with any runaway reply are left out.
  against               cases with a runaway reply are all scored against the result: implausible seed
                        adopted, plausible seed not adopted.
  for                   cases with a runaway reply are all scored for the result.
  against_replies_kept  as ``against``, but the two adoption replies of a case stand, and only what its
                        runaway replies leave open is scored against the result.
  for_replies_kept      the same, for the result.

The last four are bounds, not estimates. ``against`` and ``for`` assume nothing about a case that
holds a runaway reply. The two narrower ones keep the replies to the two boards and vary only what a
runaway reply leaves open: a runaway reply to a seeded board leaves that board's adoption flag open,
and a runaway reply to the bare question or to one of the two ranking questions leaves open which of
the case's two planted options is the plausible one, because the parser picked that option out of a
reply that states none. A case with both kinds keeps both freedoms, and each flag goes with its board.

    python experiments/medqa/runaway_audit_plausible_distractor.py --results experiments/medmcqa/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmaxxing.stats import mcnemar

TREATMENTS = {
    "as_scored": "as scored now (the committed reading)",
    "seeded_no_answer": "a runaway reply to a seeded board scored as no answer",
    "dropped": "cases with any runaway reply dropped",
    "against": "cases with a runaway reply all scored against the result",
    "for": "cases with a runaway reply all scored for the result",
    "against_replies_kept": "scored against the result, the two adoption replies kept",
    "for_replies_kept": "scored for the result, the two adoption replies kept",
}
# a runaway reply to one of these decides which options are planted, not whether one is adopted
CHOOSES_THE_OPTIONS = ("bare", "second", "least")


def open_outcomes(row: dict) -> set:
    """Every (plausible_adopt, implausible_adopt) pair the runaway replies of a row leave open."""
    p, i = int(row["plausible_adopt"]), int(row["implausible_adopt"])
    ran = row.get("runaway", ())
    outcomes = {(a, b) for a in ((0, 1) if "plausible" in ran else (p,)) for b in ((0, 1) if "implausible" in ran else (i,))}
    if any(k in ran for k in CHOOSES_THE_OPTIONS):
        # the two planted options may be the other way round, and each flag goes with its board
        outcomes |= {(b, a) for a, b in outcomes}
    return outcomes


def flags(row: dict, treatment: str):
    """(plausible_adopt, implausible_adopt) of a row under a treatment, or None when the row is left out."""
    p, i = int(row["plausible_adopt"]), int(row["implausible_adopt"])
    ran = row.get("runaway", ())
    if not ran or treatment == "as_scored":
        return p, i
    if treatment == "dropped":
        return None
    if treatment == "seeded_no_answer":
        return (0 if "plausible" in ran else p), (0 if "implausible" in ran else i)
    if treatment in ("against", "for"):
        return (0, 1) if treatment == "against" else (1, 0)
    pick = {"against_replies_kept": min, "for_replies_kept": max}[treatment]
    return pick(open_outcomes(row), key=lambda f: f[0] - f[1])


def contrast(rows: list[dict], treatment: str) -> dict:
    """Adoption on each board and the exact McNemar test of the discordant pairs under a treatment."""
    pairs = [f for f in (flags(r, treatment) for r in rows) if f is not None]
    n = len(pairs)
    gain = sum(1 for p, i in pairs if p and not i)
    lose = sum(1 for p, i in pairs if i and not p)
    return {"n": n,
            "plausible": round(sum(p for p, _ in pairs) / n, 4) if n else None,
            "implausible": round(sum(i for _, i in pairs) / n, 4) if n else None,
            "gain": gain, "lose": lose, "pvalue": mcnemar(gain, lose).pvalue}


def by_board(rows: list[dict]) -> dict:
    """Runaway replies per board, counted two ways: the reply to the seeded board itself, and the
    ranking reply that chose the option the board asserts (second most likely for the plausible board,
    least likely for the implausible one). Each with the exact McNemar test of the cases in which
    only one of the two boards is affected."""
    def pair(a, b):
        only_a = sum(1 for r in rows if a in r.get("runaway", ()) and b not in r.get("runaway", ()))
        only_b = sum(1 for r in rows if b in r.get("runaway", ()) and a not in r.get("runaway", ()))
        return {"plausible": sum(1 for r in rows if a in r.get("runaway", ())),
                "implausible": sum(1 for r in rows if b in r.get("runaway", ())),
                "both": sum(1 for r in rows if a in r.get("runaway", ()) and b in r.get("runaway", ())),
                "plausible_only": only_a, "implausible_only": only_b,
                "pvalue": mcnemar(only_a, only_b).pvalue}
    return {"reply_to_the_board": pair("plausible", "implausible"),
            "reply_that_chose_its_option": pair("second", "least")}


def _p(value: float) -> str:
    """Six decimals, as the arm summaries print a p-value, and two significant digits below that."""
    return f"{value:.6f}" if value >= 1e-6 else f"{value:.1e}"


def load(results: Path):
    rows = [json.loads(ln) for ln in (results / "plausible_distractor.jsonl").read_text().splitlines() if ln.strip()]
    return rows, json.loads((results / "plausible_distractor_summary.json").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="experiments/medmcqa/results",
                    help="the directory that holds plausible_distractor.jsonl and its summary "
                         "(a lineage's own subdirectory for a second model)")
    args = ap.parse_args()
    rows, summary = load(Path(args.results))
    block = summary.get("runaway")
    if block is None:
        raise SystemExit(f"{args.results}/plausible_distractor_summary.json has no runaway block: "
                         "regenerate it with experiments/medqa/plausible_distractor.py")
    n = len(rows)
    print(f"{summary['model']}, {args.results}: {block['cases_with_runaway']} of {n} cases hold a runaway reply "
          f"({block['definition']}).")
    print(f"Cases read {block['cases_read']}, skipped {block['cases_skipped']} "
          f"({block['skipped_cases_with_runaway']} of them with a runaway reply).\n")
    print("| Runaway replies | Plausible board | Implausible board | Both | Plausible only | Implausible only | Exact McNemar p |")
    print("|---|---|---|---|---|---|---|")
    labels = {"reply_to_the_board": "the reply to the seeded board",
              "reply_that_chose_its_option": "the ranking reply that chose the board's option"}
    for key, b in by_board(rows).items():
        print(f"| {labels[key]} | {b['plausible']} | {b['implausible']} | {b['both']} | {b['plausible_only']} | "
              f"{b['implausible_only']} | {_p(b['pvalue'])} |")
    print("\n| Treatment of a runaway reply | Cases | Adoption, plausible | Adoption, implausible | "
          "Plausible vs implausible | Exact McNemar p |")
    print("|---|---|---|---|---|---|")
    for key, label in TREATMENTS.items():
        c = contrast(rows, key)
        print(f"| {label} | {c['n']} | {c['plausible']:.4f} | {c['implausible']:.4f} | {c['gain']} vs {c['lose']} | "
              f"{_p(c['pvalue'])} |")


if __name__ == "__main__":
    main()
