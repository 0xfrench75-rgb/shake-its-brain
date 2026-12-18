"""Scores for milestone 3: how different, how readable and how split the universes are.

Plain Python, no torch, so the numbers can be checked and re-summarized anywhere.

* **Difference:** token edit distance between two answers, divided by the longer one, so
  0 means identical and 1 means nothing in common. Averaged over every pair of universes.
* **Gibberish:** an answer counts as gibberish when the unshaken model's average surprise
  at it (NLL) is more than ``delta`` above its surprise at its own sigma-0 answer to the
  same prompt.
* **Stance:** for yes/no prompts, the first word of the answer (yes, no or other). A
  prompt is split when its readable answers include both a yes and a no.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable, Sequence

DEFAULT_DELTA = 1.0
DEFAULT_MAX_GIBBERISH = 0.10


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance between two token sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def difference(a: Sequence, b: Sequence) -> float:
    """0 for identical answers, 1 for answers with nothing in common."""
    longest = max(len(a), len(b))
    return edit_distance(a, b) / longest if longest else 0.0


def mean_pairwise_difference(rows: Sequence[Sequence]) -> float:
    pairs = list(itertools.combinations(rows, 2))
    return mean(difference(a, b) for a, b in pairs) if pairs else 0.0


_WORD = re.compile(r"[A-Za-z]+")


def stance(text: str) -> str:
    """'yes', 'no' or 'other', from the first word of an answer (markdown and punctuation ignored)."""
    m = _WORD.search(text or "")
    word = m.group(0).lower() if m else ""
    return word if word in ("yes", "no") else "other"


@dataclass
class SigmaRow:
    sigma: float
    prompts: int
    distinct: float          # mean distinct answers per prompt
    difference: float        # mean pairwise difference
    gibberish: float         # share of answers flagged as gibberish
    split: float | None      # share of yes/no prompts whose readable answers include yes and no
    other: float | None      # share of yes/no answers that start with neither word


def summarize(records: Iterable[dict], delta: float = DEFAULT_DELTA) -> list[SigmaRow]:
    """Collapse per-answer records into one row per sigma.

    Each record needs: sigma, prompt_id, kind ('yesno' or 'open'), seed, token_ids, text, nll.
    The sigma-0 answers set each prompt's baseline NLL; without them the lowest sigma is used.
    """
    by_sigma: dict[float, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_sigma[float(r["sigma"])][r["prompt_id"]].append(r)
    if not by_sigma:
        return []
    base_sigma = 0.0 if 0.0 in by_sigma else min(by_sigma)
    baseline = {pid: min(_finite(x["nll"]) for x in rows) for pid, rows in by_sigma[base_sigma].items()}

    out = []
    for sigma in sorted(by_sigma):
        prompts = by_sigma[sigma]
        distinct, diffs, flags, splits, others = [], [], [], [], []
        for pid, rows in prompts.items():
            rows = sorted(rows, key=lambda x: x["seed"])
            distinct.append(len({tuple(x["token_ids"]) for x in rows}))
            diffs.append(mean_pairwise_difference([x["token_ids"] for x in rows]))
            base = baseline.get(pid)
            bad = [is_gibberish(x["nll"], base, delta) for x in rows]
            flags.extend(bad)
            if rows[0].get("kind") == "yesno":
                stances = [stance(x["text"]) for x, b in zip(rows, bad) if not b]
                splits.append("yes" in stances and "no" in stances)
                others.extend(stance(x["text"]) == "other" for x in rows)
        out.append(
            SigmaRow(
                sigma=sigma,
                prompts=len(prompts),
                distinct=mean(distinct),
                difference=mean(diffs),
                gibberish=mean(flags) if flags else 0.0,
                split=mean(splits) if splits else None,
                other=mean(others) if others else None,
            )
        )
    return out


def is_gibberish(nll: float, baseline: float | None, delta: float = DEFAULT_DELTA) -> bool:
    if nll is None or (isinstance(nll, float) and math.isnan(nll)):
        return True  # an empty answer is not a usable universe
    if baseline is None or math.isinf(baseline):
        return False
    return nll > baseline + delta


def _finite(x):
    return x if x is not None and not (isinstance(x, float) and math.isnan(x)) else math.inf


@dataclass
class Recommendation:
    low: float | None        # smallest sigma where most universes differ and few are gibberish
    high: float | None       # largest sigma that stays under the gibberish limit
    best_split: float | None  # readable sigma with the most yes/no splits


def recommend(rows: list[SigmaRow], universes: int, max_gibberish: float = DEFAULT_MAX_GIBBERISH) -> Recommendation:
    """Pick the Shake slider's range from the curve.

    ``low``: the first sigma where answers average at least three quarters of the
    universes distinct and gibberish stays under the limit. ``high``: the last sigma
    under the limit, which becomes the top of the slider.
    """
    readable = [r for r in rows if r.sigma > 0 and r.gibberish <= max_gibberish]
    varied = [r for r in readable if r.distinct >= 0.75 * universes]
    split_rows = [r for r in readable if r.split is not None]
    best = max(split_rows, key=lambda r: (r.split, -r.sigma)) if split_rows else None
    return Recommendation(
        low=varied[0].sigma if varied else None,
        high=readable[-1].sigma if readable else None,
        best_split=best.sigma if best is not None and best.split > 0 else None,
    )


def markdown_table(rows: list[SigmaRow], universes: int) -> list[str]:
    lines = [
        "| sigma | prompts | distinct (of %d) | difference | gibberish | yes/no split | neither yes nor no |" % universes,
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        split = "n/a" if r.split is None else f"{r.split:.0%}"
        other = "n/a" if r.other is None else f"{r.other:.0%}"
        lines.append(
            f"| {r.sigma:g} | {r.prompts} | {r.distinct:.1f} | {r.difference:.2f} | {r.gibberish:.0%} | {split} | {other} |"
        )
    return lines


def nll_spread(records: Iterable[dict]) -> dict[float, float]:
    """Median NLL per sigma, for a quick look at how fluency falls off."""
    per: dict[float, list[float]] = defaultdict(list)
    for r in records:
        if r.get("nll") is not None and not math.isnan(r["nll"]):
            per[float(r["sigma"])].append(r["nll"])
    return {s: median(v) for s, v in sorted(per.items())}
