"""Repair Q4 McNemar summaries from their exact discordant counts.

This is a cache-only presentation correction: it makes no model/API calls and does not alter rows.
Exact p-values are written without display rounding; a zero-discordance comparison has no test and
is written as null.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchmaxxing.degeneracy import REPO_ROOT, rounded_pvalues
from benchmaxxing.stats import mcnemar

MODEL_SLUG = "ollama_llama-3.2-11b-vision-instruct-q4_k_m"


def read_pair(parent: dict) -> tuple[int, int] | None:
    for left, right in (
        ("gain", "lose"),
        ("discordant_gain", "discordant_lose"),
        ("gained", "lost"),
        ("adopted_only_here", "resisted_only_here"),
        ("baseline_only", "candidate_only"),
        ("first_only", "second_only"),
    ):
        if isinstance(parent.get(left), int) and isinstance(parent.get(right), int):
            return parent[left], parent[right]
    return None


def value_at_locus(doc, locus: str):
    """Resolve the scanner's dotted path while preserving model IDs that contain dots."""
    node = doc
    remainder = locus
    while remainder:
        if isinstance(node, list):
            segment, dot, remainder = remainder.partition(".")
            node = node[int(segment)]
            if not dot:
                break
            continue
        if not isinstance(node, dict):
            raise KeyError(remainder)
        keys = [key for key in node if remainder == key or remainder.startswith(f"{key}.")]
        if not keys:
            raise KeyError(remainder)
        key = max(keys, key=len)
        node = node[key]
        remainder = remainder[len(key):].lstrip(".")
    return node


def main() -> None:
    files: dict[Path, dict] = {}
    changed = []
    for finding in rounded_pvalues(REPO_ROOT):
        if MODEL_SLUG not in finding.path or "nvidia_nim" in finding.path:
            continue
        doc = files.setdefault(REPO_ROOT / finding.path, json.loads((REPO_ROOT / finding.path).read_text()))
        trail = finding.locus
        parts = trail.rsplit(".", 1)
        if len(parts) != 2:
            continue
        parent = value_at_locus(doc, parts[0])
        leaf = parts[1]
        if not isinstance(parent, dict) or leaf not in parent:
            continue
        pair = read_pair(parent)
        if pair is None:
            continue
        current = parent[leaf]
        if pair[0] + pair[1] == 0:
            if current != 1.0:
                continue
            exact = None
        else:
            exact = mcnemar(*pair).pvalue
        if exact is not None and exact <= 0.0:
            raise SystemExit(f"non-positive exact result for {finding.key}: {pair}")
        if current == exact:
            continue
        parent[leaf] = exact
        changed.append((finding.path, finding.locus, pair, exact))

    if not changed:
        print("No six-decimal p-values needed correction.")
        return
    for path, doc in files.items():
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    for path, locus, pair, exact in changed:
        print(f"{path} | {locus} | discordants={pair} | p={'null' if exact is None else format(exact, '.6g')}")
    print(f"Updated {len(changed)} McNemar fields from exact counts; no model calls made.")


if __name__ == "__main__":
    main()
