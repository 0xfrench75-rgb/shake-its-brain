"""Milestone 2 benchmark: report math, plus an end-to-end run on a tiny saved model."""

import argparse

import pytest

from multiverse import bench


def fake_args(**kw):
    a = dict(model="m", seeds=[1, 2, 3, 4], sigma=0.1, max_new_tokens=8)
    a.update(kw)
    return argparse.Namespace(**a)


def test_report_compares_against_one_model():
    results = {
        "load": dict(dtype="bfloat16", device="cpu", param_mb=1000.0, peak_mb=1200.0),
        "batched": dict(tokens_per_s=20.0, peak_mb=1260.0),
        "copies": dict(tokens_per_s=5.0, peak_mb=2300.0),
    }
    md = bench.report(results, fake_args())
    assert "| batched | 20.0 | 1260 | 1.05x |" in md
    assert "| copies | 5.0 | 2300 | 1.92x |" in md
    assert "| copies, all kept loaded (estimate) | - | 4200 | 3.50x |" in md
    assert "meets the plan's bar" in md
    assert "4.0x as fast" in md


def test_end_to_end_on_tiny_model(tmp_path):
    pytest.importorskip("transformers")
    from tests.test_universes import tiny_qwen3

    tiny_qwen3().save_pretrained(tmp_path / "tiny")
    out = tmp_path / "bench.md"
    rc = bench.main(["--model", str(tmp_path / "tiny"), "--token-ids", "1,2,3,4,5", "--max-new-tokens", "4",
                     "--dtype", "float32", "--device", "cpu", "--out", str(out)])
    assert rc == 0
    md = out.read_text()
    for row in ("| load only |", "| batched |", "| copies |"):
        assert row in md
