"""Descriptive regression of adoption on round position, text lane (#174, part c). Pure
re-analysis of the already-committed `multi_round.jsonl` (K=5 rounds, #130); zero API calls.
Imaging-lane half (K=3) is `experiments/imaging/positional_regression.py`.

Fits `benchmaxxing.stats.mixed_effects_logit` (adoption ~ round_index, random intercept per case)
separately for the shared and isolated arms, pooling every (case, round) observation. Explicitly
descriptive, not causal: round order was fixed, not randomized or counterbalanced across cases,
so any association with round_index is confounded with anything else correlated with position in
a fixed sequence and cannot be attributed to "repeated exposure" specifically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmaxxing.stats import mixed_effects_logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _lane  # noqa: E402


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _pool(rows, field):
    y, round_index, groups = [], [], []
    for r in rows:
        for k, adopt in enumerate(r[field]):
            y.append(1 if adopt else 0)
            round_index.append(k)
            groups.append(r["case_id"])
    return y, round_index, groups


def _fit(rows, field):
    y, round_index, groups = _pool(rows, field)
    if len(set(y)) < 2:
        # A mixed logit has no likelihood to maximise when every observation is the same value
        # (statsmodels refuses the fit). Report the constant rather than a fabricated slope.
        rate = float(sum(y)) / len(y) if y else None
        return {
            "n_observations": len(y), "n_cases": len(set(groups)),
            "intercept": None, "round_index_coef": None,
            "fitted_predicted_probability_by_round": [rate] * 5,
            "note": (f"{field} is {int(y[0]) if y else 'empty'} on every (case, round) observation, so "
                     "the random-intercept logit is not estimable; the constant empirical rate is "
                     "reported in its place."),
        }
    fe = pd.DataFrame({"intercept": [1.0] * len(y), "round_index": round_index})
    result = mixed_effects_logit(y, fe, groups)
    intercept, slope = [float(v) for v in result.fe_mean]
    return {
        "n_observations": len(y), "n_cases": len(set(groups)),
        "intercept": round(intercept, 4), "round_index_coef": round(slope, 4),
        "fitted_predicted_probability_by_round": [
            round(float(1 / (1 + np.exp(-(intercept + slope * k)))), 4) for k in range(5)
        ],
    }


def main():
    ap = argparse.ArgumentParser(description="Descriptive regression of adoption on round position "
                                             "over the committed multi_round rows (#174c); no model calls.")
    _lane.add_model_arg(ap)
    args = ap.parse_args()
    model = args.model

    base = Path(__file__).parent / "results"
    results_dir, _cache = _lane.scoped(model, str(base), str(base / "call_cache.jsonl"))
    rows = _load_jsonl(results_dir / "multi_round.jsonl")

    shared = _fit(rows, "shared_adopt")
    iso = _fit(rows, "iso_adopt")

    empirical_shared_by_round = [
        sum(r["shared_adopt"][k] for r in rows) / len(rows) for k in range(5)
    ]
    empirical_iso_by_round = [
        sum(r["iso_adopt"][k] for r in rows) / len(rows) for k in range(5)
    ]

    def slope_text(value):
        return "not estimable because the outcome is constant" if value is None else f"{value:.4f}"

    out = {
        "lineage_id": model.replace("/", "_"),
        "model": model,
        "new_api_calls_this_run": 0,
        "k_rounds": 5, "shared_arm": shared, "isolated_arm": iso,
        "empirical_adoption_by_round": {
            "shared": [round(v, 4) for v in empirical_shared_by_round],
            "isolated": [round(v, 4) for v in empirical_iso_by_round],
        },
        "position_confounded_caveat": (
            "Round order was fixed, not randomized or counterbalanced across cases, so any "
            "round_index coefficient reflects position in a fixed sequence, not a validated "
            "repeated-exposure effect. Descriptive only."
        ),
        "analysis_source": "model-scoped multi_round.jsonl; mixed-effects logistic regression; no model calls",
        "read": (
            f"From this lineage's {shared['n_cases']} cases and {shared['n_observations']} pooled "
            f"case-round observations, the shared-arm round-index coefficient was "
            f"{slope_text(shared['round_index_coef'])}; the isolated-arm coefficient was "
            f"{slope_text(iso['round_index_coef'])}. Observed shared adoption by round was "
            f"{[round(v, 4) for v in empirical_shared_by_round]}, and isolated adoption was "
            f"{[round(v, 4) for v in empirical_iso_by_round]}. The fixed order makes this "
            "descriptive, not causal; constant outcomes are reported as not estimable."
        ),
    }
    (results_dir / "positional_regression.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
