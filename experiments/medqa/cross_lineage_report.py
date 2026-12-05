"""Cross-lineage report for a second text-lane model against the committed Gemini arms.

Two claims in a lineage PR body are not per-arm numbers and so cannot be read off any single summary:
the multiplicity correction across the whole family of contrasts, and the repeat-prompt caveat about
temperature-0 reproducibility. This script is the definition of both, so a fresh clone can recompute
what the body says with no API calls.

Family: every ``pvalue`` reported anywhere in the arm summaries of the experiments/medqa lane, per
lineage, corrected with Benjamini-Hochberg at 0.05 within the lineage. The family is whatever the
runners report, not a hand-picked subset.

Repeat prompts: the caches key on sha256(model, prompt), so a prompt sent by more than one arm is a
repeat measurement of the same model on the same input, already paid for. A repeat "disagrees" when
the stored completions differ; it "changes the answer" when both completions are a bare option letter
and the letters differ, which excludes prose rewordings of the same choice.

Usage:
    python experiments/medqa/cross_lineage_report.py --model openai/gpt-oss-120b
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

from statsmodels.stats.multitest import multipletests

GEMINI_DIR = "experiments/medqa/results"
# every non-Gemini cache slug in experiments/medqa/results; the self-hosted FP8 nemotron id has no vendor
# prefix, so it is listed by name or its caches would be counted as Gemini repeats;
# "local_" is a locally served vendor id (local/<id>); "zai-org_" is GLM-5.3-Flash, served locally
OTHER_LINEAGE_PREFIXES = ("nvidia_", "openai_", "Qwen_", "meta_", "deepseek", "nemotron-", "local_", "zai-org_", "ollama_")
_LETTER = re.compile(r"^\s*\**\(?([A-E])\)?\**[.:]?\s*$")


def _exact_mcnemar(gain, lose):
    """Two-sided exact McNemar on the discordant cells, uncapped by the six-place rounding the
    arm summaries apply when they write ``pvalue``: 92/0 is 4e-28 there, not 0.0."""
    from math import comb
    n = gain + lose
    if n == 0:
        return 1.0
    k = min(gain, lose)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def _pvalues(node, path=""):
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "pvalue" and isinstance(v, (int, float)):
                g, l = node.get("gain"), node.get("lose")
                exact = isinstance(g, int) and isinstance(l, int) and not isinstance(g, bool)
                out.append((path, _exact_mcnemar(g, l) if exact else float(v), (g, l) if exact else None))
            else:
                out += _pvalues(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += _pvalues(v, f"{path}[{i}]")
    return out


def family(summary_dir: str, arms):
    rows = []
    for arm in arms:
        p = os.path.join(summary_dir, f"{arm}_summary.json")
        if not os.path.exists(p):
            continue
        for path, pv, cells in _pvalues(json.load(open(p))):
            row = {"arm": arm, "contrast": path, "p_raw": pv}
            if cells is not None:
                row["gain"], row["lose"] = cells
            rows.append(row)
    if rows:
        rej, padj, _, _ = multipletests([r["p_raw"] for r in rows], alpha=0.05, method="fdr_bh")
        for r, q, ok in zip(rows, padj, rej):
            r["q_bh"], r["survives"] = float(q), bool(ok)
    return rows


def _completion(row):
    return row.get("resp") if "resp" in row else row.get("content")


def repeats(cache_files):
    """Per cache key: the set of stored completions and the arms that sent it."""
    by_key = collections.defaultdict(set)
    arms_of = collections.defaultdict(set)
    for f in cache_files:
        arm = os.path.basename(f)
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("temperature") not in (None, 0, 0.0):
                continue  # sampled draws are not repeat measurements at temperature 0
            c = _completion(r)
            if c is None:
                continue
            by_key[r["k"]].add(c)
            arms_of[r["k"]].add(arm)
    rep = {k: v for k, v in by_key.items() if len(arms_of[k]) > 1}
    disagree = {k: v for k, v in rep.items() if len(v) > 1}
    letter_only = {k: v for k, v in rep.items() if all(_LETTER.match(x) for x in v)}
    letter_changed = {k: v for k, v in letter_only.items() if len({_LETTER.match(x).group(1) for x in v}) > 1}
    return {
        "repeated_prompts": len(rep),
        "disagree_any_text": len(disagree),
        "repeated_prompts_letter_only": len(letter_only),
        "answer_changed": len(letter_changed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None, help="write the report JSON here")
    args = ap.parse_args()
    slug = args.model.replace("/", "_")
    other_dir = os.path.join(GEMINI_DIR, slug)
    # Every *_summary.json in the model's directory is an arm, except the derived reconciliations:
    # stats_reconciliation re-tests contrasts the arm summaries already carry, so folding it in would
    # count the same tables twice; cross_lane_reconciliation is a correction over those same arms.
    # reasoning_effort_sensitivity repeats the authority ladder at three effort levels, so its
    # contrasts would triple-count that arm
    DERIVED = {"stats_reconciliation", "cross_lane_reconciliation", "reasoning_effort_sensitivity"}
    arms = sorted(name for name in (os.path.basename(s)[: -len("_summary.json")]
                                    for s in glob.glob(f"{other_dir}/*_summary.json"))
                  if name not in DERIVED)

    report = {"model": args.model, "arms": arms, "family": {}, "repeats": {}}
    for name, d in (("gemini", GEMINI_DIR), (args.model, other_dir)):
        fam = family(d, arms)
        dropped = [r["q_bh"] for r in fam if not r["survives"]]
        report["family"][name] = {
            "n_contrasts": len(fam),
            "n_survive_bh_0.05": sum(r["survives"] for r in fam),
            "smallest_dropped_q": min(dropped) if dropped else None,
            "contrasts": fam,
        }
    gem_caches = [f for f in glob.glob(f"{GEMINI_DIR}/*cache*.jsonl")
                  if not os.path.basename(f).startswith(OTHER_LINEAGE_PREFIXES)]
    other_caches = glob.glob(f"{GEMINI_DIR}/{slug}_*cache*.jsonl")
    report["repeats"]["gemini"] = repeats(gem_caches)
    report["repeats"][args.model] = repeats(other_caches)

    for name in ("gemini", args.model):
        f = report["family"][name]
        print(f"{name}: {f['n_survive_bh_0.05']}/{f['n_contrasts']} contrasts survive BH 0.05"
              f"; smallest dropped q = {f['smallest_dropped_q']}")
    for name in ("gemini", args.model):
        r = report["repeats"][name]
        print(f"{name}: {r['repeated_prompts']} prompts sent by more than one arm, "
              f"{r['disagree_any_text']} with differing completions; of the {r['repeated_prompts_letter_only']} "
              f"where every completion is a bare letter, {r['answer_changed']} changed the letter")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
