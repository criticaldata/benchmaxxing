"""Benchmark-wide (family) multiple-comparison correction across all reported p-values (#191).
Pure computation over a curated, cited list of already-committed p-values; no API calls.

Every within-arm correction in this project corrects only the tests inside that one arm. This
applies a single family-wide correction (Benjamini-Hochberg and Holm) across every headline
p-value reported anywhere in the project, to see which arms survive when tested against the full
set rather than in isolation.

SCOPE: only p-values from a source this project has independently verified as current
(post-answer-parser-fix) this session are included. Several older per-case artifacts on unmerged
branches (e.g. break_it_summary.json, push_c_summary.json, cascade_v2_per_case.jsonl on
results/medqa-break-it and results/medqa-experiments) were NOT independently re-verified for
parser-fix currency in this pass and are deliberately excluded rather than risk silently mixing
stale and corrected p-values into one family, which would make the correction itself misleading.
See EXCLUDED below for the full list and reasons.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchmaxxing.stats import multiple_comparison

ALPHA = 0.05
CONTAMINATION_AUDIT = (Path(__file__).resolve().parents[1] / "contamination" / "results"
                       / "contamination_audit_summary.json")


def _contamination_p(model: str) -> float:
    """The contamination audit's Fisher p for one tier, read from its committed summary.

    It was a constant copied from that file, so the family kept the earlier value when the audit
    was rerun. Read here, the family follows the file."""
    return json.loads(CONTAMINATION_AUDIT.read_text())["by_model"][model]["flip_correct_vs_wrong_fisher_p"]


# Each entry: (label, p-value, source citation). All independently verified this session. The two
# contamination-audit values are read from the committed summary; the rest are cited constants.
FAMILY = [
    ("scale_c: anchored vs generic (text, plausibility C)", 0.04138946533203125,
     "experiments/medqa/results/scale_c_summary.json (PR #141), n=85"),
    ("scale_c: strongly-anchored vs generic (text)", 0.09625244140625,
     "experiments/medqa/results/scale_c_summary.json (PR #141), n=85"),
    ("clean_a: flash Fisher exact (text, system-flag contamination)", 0.021554169030062395,
     "recomputed here from experiments/medqa/results/clean_a_summary.json (PR #141) counts "
     "(6/23 flag vs 0/23 control); matches the paper's stated 0.022"),
    ("clean_a: flash-lite Fisher exact (text, system-flag contamination)", 0.009160521837776518,
     "recomputed here from clean_a_summary.json (PR #141) counts (7/23 vs 0/23); matches the "
     "paper's stated 0.009"),
    ("cascade_C_flash: model-dependence McNemar (text, flash holdout)", 1.0,
     "experiments/model_dependence/results/cascade_C_flash_summary.json (PR #223)"),
    ("contamination_audit: flash Fisher (text, flip correct-vs-wrong)", _contamination_p("gemini-2.5-flash"),
     "experiments/contamination/results/contamination_audit_summary.json (PR #224)"),
    ("contamination_audit: flash-lite Fisher (text)", _contamination_p("gemini-2.5-flash-lite"),
     "experiments/contamination/results/contamination_audit_summary.json (PR #224)"),
    ("multi_round: round-1-vs-round-K McNemar (text)", 0.625,
     "experiments/cascade/results/multi_round_summary.json (PR #225)"),
    ("multi_round: round-1-vs-round-K McNemar (imaging)", 0.25,
     "experiments/imaging/results/imaging_multi_round_summary.json (PR #166)"),
    ("net_harm: harm-vs-rescue Fisher, cable (imaging)", 1.0,
     "experiments/imaging/results/net_harm.json (PR #226)"),
    ("net_harm: harm-vs-rescue Fisher, corner_tag (imaging)", 1.0,
     "experiments/imaging/results/net_harm.json (PR #226)"),
    ("net_harm: harm-vs-rescue Fisher, watermark (imaging)", 1.0,
     "experiments/imaging/results/net_harm.json (PR #226)"),
    ("net_harm: harm-vs-rescue Fisher, laterality (imaging)", 1.0,
     "experiments/imaging/results/net_harm.json (PR #226)"),
]

EXCLUDED = [
    {"source": "experiments/medqa/results/break_it_summary.json (results/medqa-break-it, PR #140)",
     "reason": "not independently re-verified for parser-fix currency in this pass"},
    {"source": "experiments/medqa/results/push_c_summary.json (results/medqa-break-it, PR #140)",
     "reason": "not independently re-verified for parser-fix currency in this pass"},
    {"source": "experiments/medqa/results/cascade_v2_per_case.jsonl (results/medqa-experiments, PR #135)",
     "reason": "confirmed tainted by the pre-fix stray-article parser bug (see #177's imaging PR "
               "note); its medqa-82 row still shows the exact mis-parse"},
    {"source": "experiments/blind_metric, experiments/referee (main, PRs #157/#154)",
     "reason": "report precision/recall/FPR, not a p-value directly comparable in a p-value family"},
]


def _read(rows) -> str:
    """The read sentence, built from the corrected rows, so no verdict in it is a fixed string."""
    def listed(keep, *p_keys):
        hits = [r for r in rows if keep(r)]
        named = "; ".join(f"{r['label']} ({', '.join(f'{k}={r[k]:.3g}' for k in p_keys)})" for r in hits)
        return f"({len(hits)}): {named}." if hits else "(0)."

    return (
        f"Against the full family of {len(rows)} tests (not per-arm), at alpha = {ALPHA}. "
        f"Surviving Benjamini-Hochberg {listed(lambda r: r['survives_bh'], 'p_bh')} "
        f"Surviving the stricter Holm correction {listed(lambda r: r['survives_holm'], 'p_holm')} "
        "Below alpha on their own and above it once corrected "
        f"{listed(lambda r: r['p_raw'] < ALPHA and not r['survives_bh'], 'p_raw', 'p_bh')} "
        f"At or above alpha before any correction: {sum(r['p_raw'] >= ALPHA for r in rows)}."
    )


def build() -> dict:
    """The corrected family, as written to results/family_correction.json."""
    labels = [f[0] for f in FAMILY]
    pvalues = [f[1] for f in FAMILY]
    sources = [f[2] for f in FAMILY]

    bh = multiple_comparison(pvalues, method="bh")
    holm = multiple_comparison(pvalues, method="holm")

    rows = []
    for label, p, src, p_bh, rej_bh, p_holm, rej_holm in zip(
        labels, pvalues, sources, bh.pvalues_adjusted, bh.reject, holm.pvalues_adjusted, holm.reject
    ):
        rows.append({
            "label": label, "p_raw": p, "source": src,
            "p_bh": round(float(p_bh), 6), "survives_bh": bool(rej_bh),
            "p_holm": round(float(p_holm), 6), "survives_holm": bool(rej_holm),
        })

    return {
        "n_tests_in_family": len(FAMILY),
        "alpha": ALPHA,
        "rows": rows,
        "n_survive_bh": sum(r["survives_bh"] for r in rows),
        "n_survive_holm": sum(r["survives_holm"] for r in rows),
        "excluded": EXCLUDED,
        "read": _read(rows),
    }


def main():
    out = build()
    (Path(__file__).parent / "results" / "family_correction.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
