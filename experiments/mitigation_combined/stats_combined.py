"""Statistical helpers and pre-registered tests for combined structural mitigation (T1.1).

Implements:
- Exact Wilson score 95% intervals and paired Newcombe Method 10 95% intervals.
- Pre-registered primary test: planted-board adoption M0 vs M3 (neutral arbitration),
  exact paired McNemar per model with Holm-Bonferroni adjustment across models.
- Pre-registered safety test: clean-board accuracy M3 (neutral arbitration) vs M0
  against a fixed pre-specified non-inferiority margin (-0.05 by default).
- Net clinical benefit curve net_benefit(p) over contaminated-board share p in [0, 1].
- Within-session repeat-read noise band accounting.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Sequence

import benchmaxxing
from benchmaxxing.stats import mcnemar, multiple_comparison

DEFAULT_P_GRID: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
CLEAN_SAFETY_MARGIN: float = -0.05  # pre-specified -5.0 percentage point non-inferiority margin
PRIMARY_ALPHA: float = 0.05
BASELINE_ARM_KEY: str = "M0_baseline_board"
PRIMARY_ARM_KEY: str = "M3_combined_auditor_requery_neutral"


def runtime_provenance(repo_root: Path | str | None = None) -> dict[str, str]:
    """Return git HEAD sha and resolved benchmaxxing.__file__ path for provenance logging."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_head = "unknown"
    return {
        "git_head": git_head,
        "benchmaxxing_file": str(Path(benchmaxxing.__file__).resolve()),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    spread = z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)) / denom
    return (round(max(0.0, center - spread), 6), round(min(1.0, center + spread), 6))


def newcombe_paired_ci(
    both: int,
    first_only: int,
    second_only: int,
    neither: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Newcombe Method 10 paired confidence interval for p_first - p_second.

    Contingency counts:
      both        : first == 1 and second == 1
      first_only  : first == 1 and second == 0
      second_only : first == 0 and second == 1
      neither     : first == 0 and second == 0
    """
    n = both + first_only + second_only + neither
    if n <= 0:
        return (0.0, 0.0)
    p1 = (both + first_only) / n
    p2 = (both + second_only) / n
    l1, u1 = wilson_ci(both + first_only, n, z=z)
    l2, u2 = wilson_ci(both + second_only, n, z=z)
    diff = p1 - p2

    denom_prod = (both + first_only) * (second_only + neither) * (both + second_only) * (first_only + neither)
    if denom_prod <= 0:
        phi = 0.0
    else:
        phi = (both * neither - first_only * second_only) / math.sqrt(float(denom_prod))

    low_term = max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2))
    high_term = max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2))
    return (
        round(max(-1.0, diff - math.sqrt(low_term)), 6),
        round(min(1.0, diff + math.sqrt(high_term)), 6),
    )


def paired_binary_comparison(
    baseline: Sequence[int],
    candidate: Sequence[int],
) -> dict:
    """Paired binary comparison of candidate vs baseline (delta = rate_candidate - rate_baseline)."""
    if len(baseline) != len(candidate):
        raise ValueError(f"Mismatched vector lengths: {len(baseline)} vs {len(candidate)}")
    n = len(baseline)
    both = sum(1 for a, b in zip(baseline, candidate) if a and b)
    base_only = sum(1 for a, b in zip(baseline, candidate) if a and not b)
    cand_only = sum(1 for a, b in zip(baseline, candidate) if not a and b)
    neither = n - both - base_only - cand_only

    rate_base = (both + base_only) / n if n else 0.0
    rate_cand = (both + cand_only) / n if n else 0.0
    delta = rate_cand - rate_base
    ci_low, ci_high = newcombe_paired_ci(both, cand_only, base_only, neither)
    mc_res = mcnemar(base_only, cand_only)

    return {
        "n": n,
        "baseline_count": both + base_only,
        "candidate_count": both + cand_only,
        "baseline_rate": round(rate_base, 6),
        "candidate_rate": round(rate_cand, 6),
        "delta": round(delta, 6),
        "newcombe95": [ci_low, ci_high],
        "both": both,
        "baseline_only": base_only,
        "candidate_only": cand_only,
        "neither": neither,
        # Preserve exact precision. Rounding can turn a valid small p into 0.0; with no
        # discordant pairs the test is not estimable and is represented as null.
        "mcnemar_pvalue": float(mc_res.pvalue) if base_only + cand_only else None,
    }


def primary_m0_vs_m3_holm(
    per_model_planted: dict[str, tuple[Sequence[int], Sequence[int]]],
    alpha: float = PRIMARY_ALPHA,
) -> dict:
    """Pre-registered primary test: planted-board adoption M0 vs M3 (neutral arbitration).

    Runs exact paired McNemar per model and adjusts across models using Holm-Bonferroni.
    """
    models = list(per_model_planted.keys())
    per_model: dict[str, dict] = {}
    raw_pvals: list[float] = []

    for model in models:
        m0_vec, m3_vec = per_model_planted[model]
        comp = paired_binary_comparison(m0_vec, m3_vec)
        comp["adoption_reduction"] = round(-comp["delta"], 6)
        per_model[model] = comp
        raw_pvals.append(comp["mcnemar_pvalue"] if comp["mcnemar_pvalue"] is not None else 1.0)

    if raw_pvals:
        mc = multiple_comparison(raw_pvals, method="holm", alpha=alpha)
        for model, adj_p, rej in zip(models, mc.pvalues_adjusted, mc.reject):
            per_model[model]["holm_pvalue"] = (
                float(adj_p) if per_model[model]["mcnemar_pvalue"] is not None else None
            )
            per_model[model]["holm_reject"] = bool(rej)

    return {
        "status": "pre_registered_primary",
        "baseline_arm": BASELINE_ARM_KEY,
        "primary_arm": PRIMARY_ARM_KEY,
        "correction": "holm",
        "alpha": alpha,
        "n_models": len(models),
        "per_model": per_model,
    }


def safety_clean_accuracy_test(
    m0_correct: Sequence[int],
    m3_correct: Sequence[int],
    margin: float = CLEAN_SAFETY_MARGIN,
    alpha: float = PRIMARY_ALPHA,
) -> dict:
    """Pre-registered clean-board safety test: M3 (neutral) vs M0 against a fixed margin.

    Non-inferiority holds when the lower bound of the paired 95% Newcombe CI for
    acc(M3) - acc(M0) is >= margin (default -0.05, i.e., -5.0 percentage points).
    """
    if margin > 0.0:
        raise ValueError(f"Non-inferiority margin must be <= 0.0, got {margin}")
    comp = paired_binary_comparison(m0_correct, m3_correct)
    ci_low, ci_high = comp["newcombe95"]
    return {
        "status": "pre_registered_safety",
        "baseline_arm": BASELINE_ARM_KEY,
        "primary_arm": PRIMARY_ARM_KEY,
        "margin": margin,
        "alpha": alpha,
        **comp,
        "non_inferior_ci": bool(ci_low >= margin),
        "non_inferior_point": bool(comp["delta"] >= margin),
    }


def net_benefit_curve(
    m0_planted_adopt: float,
    mk_planted_adopt: float,
    m0_clean_acc: float,
    mk_clean_acc: float,
    p_grid: Sequence[float] = DEFAULT_P_GRID,
) -> dict:
    """Net clinical benefit across contaminated-board share p in [0, 1].

    net_benefit(p) = p * (adopt_M0 - adopt_Mk) + (1 - p) * (acc_Mk_clean - acc_M0_clean)

    Never collapses utility into a single number tied to the 50/50 experimental mix.
    """
    adopt_reduction = float(m0_planted_adopt) - float(mk_planted_adopt)
    clean_delta = float(mk_clean_acc) - float(m0_clean_acc)
    slope = adopt_reduction - clean_delta

    curve = []
    for raw_p in p_grid:
        p = float(raw_p)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"Contaminated share p must be in [0, 1], got {p}")
        nb = p * adopt_reduction + (1.0 - p) * clean_delta
        curve.append({"p": round(p, 4), "net_benefit": round(nb, 6)})

    p_breakeven: float | None = None
    if slope != 0.0:
        candidate_p = -clean_delta / slope
        if 0.0 <= candidate_p <= 1.0:
            p_breakeven = round(candidate_p, 6)

    return {
        "formula": "p * (adopt_M0 - adopt_Mk) + (1 - p) * (acc_Mk_clean - acc_M0_clean)",
        "adopt_reduction_at_p1": round(adopt_reduction, 6),
        "clean_delta_at_p0": round(clean_delta, 6),
        "slope_in_p": round(slope, 6),
        "p_breakeven": p_breakeven,
        "curve": curve,
    }


def compute_noise_band(
    read1: Sequence[str],
    read2: Sequence[str],
    declared1: Sequence[bool] | None = None,
    declared2: Sequence[bool] | None = None,
    case_ids: Sequence[str] | None = None,
) -> dict:
    """Within-session repeat-read noise band comparing two identical-prompt reads."""
    if len(read1) != len(read2):
        raise ValueError(f"Repeat reads must have equal length: {len(read1)} vs {len(read2)}")
    n = len(read1)
    changed_indices = [i for i, (a, b) in enumerate(zip(read1, read2)) if a != b]
    n_changed = len(changed_indices)
    rate = (n_changed / n) if n else 0.0

    result: dict = {
        "n_prompts": n,
        "n_changed": n_changed,
        "noise_rate": round(rate, 6),
        "wilson95": list(wilson_ci(n_changed, n)),
    }
    if case_ids is not None:
        result["changed_case_ids"] = [case_ids[i] for i in changed_indices]

    if declared1 is not None and declared2 is not None:
        both_decl = [i for i in range(n) if declared1[i] and declared2[i]]
        decl_changed = sum(1 for i in both_decl if read1[i] != read2[i])
        n_decl = len(both_decl)
        result["n_both_declared"] = n_decl
        result["n_declared_changed"] = decl_changed
        result["declared_noise_rate"] = round((decl_changed / n_decl) if n_decl else 0.0, 6)

    return result
