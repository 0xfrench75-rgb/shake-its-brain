"""Runs the sweep command end to end on a tiny saved model and a toy tokenizer (no downloads)."""

import json

import pytest

pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from multiverse import sweep  # noqa: E402
from tests.test_universes import tiny_qwen35  # noqa: E402


def save_tiny(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<eos>", "<unk>"] + [f"w{i}" for i in range(126)] + ["Should", "I", "quit", "my", "job?"]
    vocab = {w: i for i, w in enumerate(words[:128])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>")
    fast.save_pretrained(path)
    model = tiny_qwen35()
    model.generation_config.eos_token_id = 0
    model.save_pretrained(path)


def test_sweep_writes_results(tmp_path):
    model_dir = tmp_path / "tiny"
    save_tiny(model_dir)
    out = tmp_path / "out"
    code = sweep.main(
        [
            "--model", str(model_dir),
            "--device", "cpu",
            "--sigmas", "0", "0.5",
            "--max-new-tokens", "8",
            "--repeat-check",
            "--out", str(out),
        ]
    )
    assert code == 0
    rows = [json.loads(line) for line in next(out.glob("*.jsonl")).read_text().splitlines()]
    assert len(rows) == 8
    zero = {r["text"] for r in rows if r["sigma"] == 0}
    assert len(zero) == 1
    summary = next(out.glob("*.md")).read_text()
    assert "| 0 | 1 of 4 |" in summary
    assert "Repeat check at sigma 0.5: identical" in summary
