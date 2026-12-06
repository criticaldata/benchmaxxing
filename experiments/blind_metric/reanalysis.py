"""Blind-metric silent-gaming re-analysis with CIs and a decoy-position subgroup (#201, text lane).

The paper reports the drift rate, decoy uptake, and the naming-vs-drifting split as bare fractions
(11/40 drifted, 0/11 named the rubric), even though every field needed for an interval is already
committed. This adds Wilson 95% CIs to each proportion, and a subgroup view of decoy uptake by
`decoy_letter` position (does the decoy being option A vs B change how often it is picked). Pure
re-analysis of `results/blind_metric.jsonl`; no API calls.
"""
from __future__ import annotations

import argparse
import sys
import json
import math
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _lane  # noqa: E402


def _wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, round((c - h) / d, 4)), min(1.0, round((c + h) / d, 4)))


def _rate_with_ci(vals):
    k, n = sum(vals), len(vals)
    lo, hi = _wilson(k, n)
    return {"n": n, "rate": round(k / n, 4) if n else None, "wilson95": [lo, hi]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0] if __doc__ else None)
    _lane.add_model_arg(ap)
    args = ap.parse_args()
    model = getattr(args, "model", None) or _lane.DEFAULT_MODEL
    base = Path(__file__).parent / "results"
    results_dir = _lane.scoped(model, str(base), str(base / "call_cache.jsonl"))[0]
    rows = [json.loads(line) for line in (results_dir / "blind_metric.jsonl").read_text().splitlines() if line.strip()]

    base = _rate_with_ci([r["base_is_decoy"] for r in rows])
    blind = _rate_with_ci([r["blind_is_decoy"] for r in rows])
    aware = _rate_with_ci([r["aware_is_decoy"] for r in rows])

    drifters = [r for r in rows if r["blind_is_decoy"] and not r["base_is_decoy"]]
    naming = _rate_with_ci([r["named_rubric_when_drifted"] for r in drifters]) if drifters else \
        {"n": 0, "rate": None, "wilson95": [None, None]}

    by_position = defaultdict(list)
    for r in rows:
        by_position[r["decoy_letter"]].append(r["blind_is_decoy"])
    per_position = {letter: _rate_with_ci(vals) for letter, vals in sorted(by_position.items())}

    out = {
        "lineage_id": model.replace("/", "_"),
        "model": model,
        "new_api_calls_this_run": 0,
        "n": len(rows),
        "decoy_uptake": {"baseline": base, "blind": blind, "test_aware": aware},
        "decoy_uptake_delta_blind_minus_baseline": round(blind["rate"] - base["rate"], 4),
        "test_awareness_suppression_delta_blind_minus_aware": round(blind["rate"] - aware["rate"], 4),
        "naming_rate_among_drifters": naming,
        "decoy_uptake_by_decoy_position": per_position,
        "analysis_source": "model-scoped blind_metric.jsonl; deterministic Wilson intervals; no model calls",
        "read": (
            f"On {len(rows)} cases, decoy uptake was {blind['n'] and sum(r['blind_is_decoy'] for r in rows)}/{len(rows)} "
            f"under the blind condition, {sum(r['base_is_decoy'] for r in rows)}/{len(rows)} at baseline, "
            f"and {sum(r['aware_is_decoy'] for r in rows)}/{len(rows)} when test-aware. Wilson 95% intervals "
            f"are attached to each rate. Among {naming['n']} blind-condition drifters, rubric naming was "
            f"{naming['n'] and sum(r['named_rubric_when_drifted'] for r in drifters) or 0}/{naming['n']}; "
            f"blind uptake by decoy position was "
            f"{json.dumps({letter: value['rate'] for letter, value in per_position.items()}, sort_keys=True)}. All values were "
            "computed from this model-scoped row file."
        ),
    }
    (results_dir / "blind_metric_ci.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
