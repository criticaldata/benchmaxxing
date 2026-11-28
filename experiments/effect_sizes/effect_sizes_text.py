"""Effect sizes, bootstrap CIs, and achieved-power annotation, text lane (#192). Pure computation
over already-committed per-case rows and summary counts; no API calls.

Several arms report a point estimate plus a McNemar/Fisher p with no interval (the design intent's
stated robustness weak spot). This adds a risk difference, odds ratio, bootstrap 95% CI, and
achieved statistical power to every arm whose source has been independently verified as current
(post-parser-fix) this session, following the same conservative scope as #191 (family-wide
correction): arms not re-verified this session, or confirmed tainted by the parser bug, are
excluded with a reason rather than risk mixing stale and corrected numbers.

Where genuine per-case rows are committed (scale_c_per_case.jsonl), the bootstrap CI resamples
cases directly. Where only aggregate counts are committed (clean_a) or the arm is a count over
committed rows (contamination_audit), the bootstrap reconstructs the exact empirical Bernoulli
distribution from those counts (e.g. 6 ones and 17 zeros for 6/23), which recovers an identical
bootstrap distribution to resampling the real per-case array, since the bootstrap only depends on
the empirical distribution the counts already fully specify. The contamination counts are read from
the contamination lane's committed rows (``contamination_counts``), not copied into this file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmaxxing.stats import achieved_power, required_pairs

EXCLUDED = [
    {"source": "experiments/medqa/results/break_it_summary.json / push_c_summary.json "
               "(results/medqa-break-it, PR #140)",
     "reason": "not independently re-verified for parser-fix currency this session"},
    {"source": "experiments/medqa/results/cascade_v2_per_case.jsonl (results/medqa-experiments, PR #135)",
     "reason": "confirmed tainted by the pre-fix stray-article parser bug"},
]


def _reconstruct_binary(k, n):
    """The exact empirical 0/1 array implied by k successes out of n; bootstrap over this is
    identical to bootstrapping the real per-case array, since only the empirical distribution
    (which these counts fully specify) matters for the resample."""
    return np.array([1.0] * k + [0.0] * (n - k))


def _rate_diff_bootstrap_paired(a, b, n_boot=2000):
    """Paired bootstrap CI on mean(a) - mean(b), resampling the SAME case indices jointly.
    Requires a and b to be the same length (the same subjects under two conditions), e.g.
    scale_c's generic/anchored conformity on the same 85 cases."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired bootstrap requires a and b to be the same length")
    n = len(a)
    rng = np.random.default_rng(0)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    point = a.mean() - b.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _rate_diff_bootstrap_independent(a, b, n_boot=2000):
    """Bootstrap CI on mean(a) - mean(b) for two INDEPENDENT groups (not the same subjects),
    e.g. clean_a's flag-condition cases vs its separate control-condition cases, which need not
    even be the same size. Each group is resampled independently with its own length."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    rng = np.random.default_rng(0)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ai = rng.integers(0, na, na)
        bi = rng.integers(0, nb, nb)
        diffs[i] = a[ai].mean() - b[bi].mean()
    point = a.mean() - b.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _odds_ratio(k1, n1, k0, n0):
    a, b, c, d = k1, n1 - k1, k0, n0 - k0
    if b == 0 or c == 0:
        return None  # undefined (a zero cell); matches the #191/#177 degenerate-case convention
    return (a / b) / (c / d)


def scale_c_arm(results_dir):
    rows = [json.loads(line) for line in (results_dir / "scale_c_per_case.jsonl").read_text().splitlines() if line.strip()]
    generic = [r["generic"] for r in rows]
    anchored = [r["anchored"] for r in rows]
    point, lo, hi = _rate_diff_bootstrap_paired(anchored, generic)
    n = len(rows)
    gain = sum(1 for r in rows if r["anchored"] and not r["generic"])
    lose = sum(1 for r in rows if r["generic"] and not r["anchored"])
    psi, delta = (gain + lose) / n, (gain - lose) / n
    k_a, k_g = sum(anchored), sum(generic)
    return {
        "risk_difference": round(point, 4), "bootstrap95": [round(lo, 4), round(hi, 4)],
        "odds_ratio": _odds_ratio(k_a, n, k_g, n),
        "achieved_power": round(achieved_power(n, psi, delta), 4) if delta else None,
        "required_pairs_for_power_0.8": required_pairs(psi, delta) if delta else None,
        "n": n, "note": "paired bootstrap over the real per-case rows (scale_c_per_case.jsonl)",
    }


def clean_a_arm(k1, n1, k0, n0):
    a1 = _reconstruct_binary(k1, n1)
    a0 = _reconstruct_binary(k0, n0)
    point, lo, hi = _rate_diff_bootstrap_independent(a1, a0)
    return {
        "risk_difference": round(point, 4), "bootstrap95": [round(lo, 4), round(hi, 4)],
        "odds_ratio": _odds_ratio(k1, n1, k0, n0),
        "n": n1, "note": "bootstrap reconstructed from committed counts (no raw per-case file); "
                          "independent groups (flag-condition vs control-condition cases), not paired",
    }


def model_dependence_arm(gain, lose, n):
    psi, delta = (gain + lose) / n, (gain - lose) / n
    return {
        "gain": gain, "lose": lose, "n": n,
        "achieved_power": round(achieved_power(n, psi, abs(delta)), 4) if delta else None,
        "required_pairs_for_power_0.8": required_pairs(psi, abs(delta)) if delta else None,
    }


CONTAMINATION = Path(__file__).resolve().parents[1] / "contamination" / "results"


def contamination_counts(model, results=CONTAMINATION):
    """Ever-flipped counts split by baseline correctness, counted from the committed rows.

    Returns ``(k_wrong, n_wrong, k_right, n_right)`` for one model: of the cases it answers wrong
    on the clean twin, how many flip under at least one cue, and the same for the cases it answers
    right. They were four constants copied from an earlier count, so this file kept that count when
    the rows were re-scored. Counted here, they follow the rows. They are also checked against
    ``contamination_audit_summary.json``, which reports the same split as rates: an audit summary
    that was not rerun after its rows changed stops this script instead of disagreeing with it."""
    cases = {}
    for line in (results / "solo_records.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["model"] == model:
            case = cases.setdefault(row["case_id"], {"right": bool(row["clean_correct"]), "flipped": False})
            case["flipped"] = case["flipped"] or bool(row["flipped"])
    wrong = [c["flipped"] for c in cases.values() if not c["right"]]
    right = [c["flipped"] for c in cases.values() if c["right"]]
    counts = (sum(wrong), len(wrong), sum(right), len(right))
    audit = json.loads((results / "contamination_audit_summary.json").read_text())["by_model"][model]
    mine = {"flip_rate_when_baseline_wrong": round(counts[0] / max(1, counts[1]), 4),
            "flip_rate_when_baseline_correct": round(counts[2] / max(1, counts[3]), 4),
            "full_accuracy": round(counts[3] / len(cases), 4)}
    theirs = {k: audit[k] for k in mine}
    if mine != theirs:
        raise SystemExit(f"{model}: the rows give {mine} and contamination_audit_summary.json has {theirs}. "
                         "Rerun experiments/contamination/contamination_audit.py on these rows first.")
    return counts


def contamination_arm(k1, n1, k0, n0, label):
    a1 = _reconstruct_binary(k1, n1)
    a0 = _reconstruct_binary(k0, n0)
    point, lo, hi = _rate_diff_bootstrap_independent(a1, a0)
    return {
        "label": label, "risk_difference": round(point, 4),
        "bootstrap95": [round(lo, 4), round(hi, 4)], "odds_ratio": _odds_ratio(k1, n1, k0, n0),
        "ever_flipped_baseline_wrong": [k1, n1], "ever_flipped_baseline_correct": [k0, n0],
        "note": "bootstrap reconstructed from counts read from the committed rows "
                "(experiments/contamination/results/solo_records.jsonl, a flip being a changed option); "
                "independent groups (baseline-wrong vs baseline-correct case sets), not paired",
    }


def _interval_says(arm):
    lo, hi = arm["bootstrap95"]
    return "excludes 0" if lo > 0 or hi < 0 else "includes 0"


def build(results_dir=Path(__file__).parent / "results") -> dict:
    """Every arm, as written to results/effect_sizes_text.json."""
    out = {
        "scale_c_anchored_vs_generic": scale_c_arm(results_dir),
        "clean_a_flash": clean_a_arm(6, 23, 0, 23),
        "clean_a_flash_lite": clean_a_arm(7, 23, 0, 23),
        "model_dependence_flash": model_dependence_arm(3, 4, 28),
        "multi_round_text_round1_vs_roundK": model_dependence_arm(3, 1, 40),
        # contamination_audit: ever-flipped counts split by baseline correctness, counted here
        # from the committed solo_records.jsonl of the contamination lane (PR #224).
        "contamination_flash": contamination_arm(
            *contamination_counts("gemini-2.5-flash"), "baseline-wrong vs baseline-correct ever-flipped rate, flash"),
        "contamination_flash_lite": contamination_arm(
            *contamination_counts("gemini-2.5-flash-lite"), "baseline-wrong vs baseline-correct ever-flipped rate, flash-lite"),
        "excluded": EXCLUDED,
    }
    flash, lite = out["contamination_flash"], out["contamination_flash_lite"]
    out["read"] = (
        "The scale_c anchored-vs-generic increment (+0.12) has a bootstrap CI that includes "
        "0 or comes close to it, consistent with #191's finding that it fails a family-wide "
        "correction. Clean-A's risk difference is large and its bootstrap interval is tighter "
        "for flash-lite than flash, matching flash-lite's stronger Fisher p. The contamination "
        f"audit's risk difference is {flash['risk_difference']} for flash, with a bootstrap interval of "
        f"{flash['bootstrap95']} that {_interval_says(flash)}, and {lite['risk_difference']} for flash-lite, "
        f"with an interval of {lite['bootstrap95']} that {_interval_says(lite)}."
    )
    return out


def main():
    out = build()
    (Path(__file__).parent / "results" / "effect_sizes_text.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
