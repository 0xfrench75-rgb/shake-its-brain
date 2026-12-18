"""The milestone 3 scores, on hand-made answers (no model needed)."""

import math

import pytest

from multiverse import metrics


def test_edit_distance_and_difference():
    assert metrics.edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert metrics.edit_distance([1, 2, 3], [1, 3]) == 1
    assert metrics.edit_distance([], [4, 5]) == 2
    assert metrics.difference([1, 2], [1, 2]) == 0
    assert metrics.difference([1, 2], [3, 4]) == 1
    assert metrics.difference([], []) == 0
    assert metrics.mean_pairwise_difference([[1, 2], [1, 2], [3, 4]]) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "text, want",
    [("Yes, because...", "yes"), ("**No.** It's risky", "no"), ("  yes", "yes"), ("Maybe", "other"),
     ("Yesterday I", "other"), ("", "other"), ("No", "no")],
)
def test_stance_reads_the_first_word(text, want):
    assert metrics.stance(text) == want


def rec(sigma, pid, seed, tokens, text="Yes", nll=1.0, kind="yesno"):
    return dict(sigma=sigma, prompt_id=pid, kind=kind, seed=seed, token_ids=tokens, text=text, nll=nll)


def test_summarize_and_recommend():
    records = []
    for pid in ("yn00", "yn01"):
        for seed in (1, 2, 3, 4):
            records.append(rec(0.0, pid, seed, [1, 2, 3], "Yes", 1.0))
            # sigma 0.1: all different, readable, one prompt splits yes/no
            text = ("Yes" if seed <= 2 else "No") if pid == "yn00" else "Yes"
            records.append(rec(0.1, pid, seed, [1, 2, seed + 10], text, 1.3))
            # sigma 0.5: all different, half gibberish
            records.append(rec(0.5, pid, seed, [seed, 9, 9], "qz", 1.0 + (3.0 if seed % 2 else 0.2)))
    rows = metrics.summarize(records, delta=1.0)
    assert [r.sigma for r in rows] == [0.0, 0.1, 0.5]
    zero, mid, high = rows
    assert zero.distinct == 1 and zero.difference == 0 and zero.gibberish == 0
    assert mid.distinct == 4 and mid.gibberish == 0 and mid.split == 0.5
    assert high.gibberish == 0.5 and high.other == 1.0
    r = metrics.recommend(rows, universes=4, max_gibberish=0.1)
    assert (r.low, r.high, r.best_split) == (0.1, 0.1, 0.1)
    table = metrics.markdown_table(rows, 4)
    assert table[2].startswith("| 0 | 2 | 1.0 | 0.00 | 0% |")


def test_empty_answers_count_as_gibberish():
    assert metrics.is_gibberish(math.nan, 1.0)
    assert not metrics.is_gibberish(1.5, 1.0, delta=1.0)
    assert metrics.is_gibberish(2.5, 1.0, delta=1.0)
    assert not metrics.is_gibberish(9.0, None)


def test_recommend_with_nothing_readable():
    rows = [metrics.SigmaRow(0.0, 1, 1, 0, 0.0, None, None), metrics.SigmaRow(0.3, 1, 4, 0.9, 0.8, None, None)]
    r = metrics.recommend(rows, universes=4)
    assert (r.low, r.high, r.best_split) == (None, None, None)
