"""Milestone 3 calibration end to end on a tiny saved model, plus the batched scorer."""

import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from multiverse import calibrate  # noqa: E402
from multiverse.universes import answer_nlls, mean_nll  # noqa: E402
from tests.test_sweep import save_tiny  # noqa: E402
from tests.test_universes import PROMPT, tiny_qwen3, tiny_qwen35  # noqa: E402


@pytest.mark.parametrize("make", [tiny_qwen3, tiny_qwen35], ids=["qwen3", "qwen3.5-hybrid"])
def test_batched_scores_match_one_at_a_time(make):
    model = make()
    answers = [[1, 2, 3], [], [4, 5, 6, 7, 8], [9]]
    batched = answer_nlls(model, PROMPT, answers)
    for a, b in zip(answers, batched):
        if not a:
            assert b != b  # NaN for an empty answer
        else:
            assert b == pytest.approx(mean_nll(model, PROMPT, a), rel=1e-4, abs=1e-5)


def test_calibrate_run_then_summarize(tmp_path):
    model_dir = tmp_path / "tiny"
    save_tiny(model_dir)
    out = tmp_path / "out"
    code = calibrate.main(
        ["run", "--model", str(model_dir), "--device", "cpu", "--limit", "2", "--seeds", "1", "2", "3",
         "--sigmas", "0", "0.5", "--max-new-tokens", "6", "--out", str(out)]
    )
    assert code == 0
    files = list(out.glob("*.jsonl"))
    rows = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert len(rows) == 2 * 2 * 3  # prompts x sigmas x seeds
    assert {r["kind"] for r in rows} == {"yesno", "open"}
    zero = [r for r in rows if r["sigma"] == 0]
    for pid in {r["prompt_id"] for r in zero}:
        assert len({tuple(r["token_ids"]) for r in zero if r["prompt_id"] == pid}) == 1
    summary = (out / "summary.md").read_text()
    assert "| 0 | 2 | 1.0 | 0.00 |" in summary
    assert "Suggested slider" in summary

    # Re-summarizing split files gives the same table.
    merged = tmp_path / "merged"
    assert calibrate.main(["summarize", str(files[0]), "--out", str(merged)]) == 0
    assert (merged / "summary.md").read_text() == summary
