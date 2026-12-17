"""Checks the universe logic on tiny, randomly initialized models (no downloads)."""

import pytest
import torch

from multiverse.universes import (
    count_parameters,
    generate_universes,
    make_noise,
    mean_nll,
    norm_modules,
    universe_batch,
)

transformers = pytest.importorskip("transformers")

SEEDS = [1, 2, 3, 4]


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval()


def tiny_hybrid():
    """A tiny Qwen3-Next model: Gated DeltaNet layers with a gated norm, plus attention layers."""
    mod = pytest.importorskip("transformers.models.qwen3_next")
    cfg = mod.Qwen3NextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    return mod.Qwen3NextForCausalLM(cfg).eval()


def tiny_qwen35():
    """A tiny Qwen3.5 text model, the same architecture family as Qwen3.5-2B (DeltaNet + attention)."""
    mod = pytest.importorskip("transformers.models.qwen3_5")
    cfg = mod.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    return mod.Qwen3_5ForCausalLM(cfg).eval()


MODELS = [
    pytest.param(tiny_qwen3, id="qwen3"),
    pytest.param(tiny_hybrid, id="qwen3-next-hybrid"),
    pytest.param(tiny_qwen35, id="qwen3.5-hybrid"),
]


def test_qwen35_shakes_gated_and_qk_norms():
    names = [type(m).__name__ for _, m in norm_modules(tiny_qwen35())]
    assert any("Gated" in n for n in names), names
PROMPT = torch.tensor([[5, 17, 42, 9, 3, 77]])


def run(model, sigma, mode="batched", seeds=SEEDS, tokens=12):
    outs = generate_universes(model, PROMPT, seeds, sigma, tokens, mode, eos_token_id=None, pad_token_id=0)
    return [o.token_ids for o in outs]


@pytest.mark.parametrize("make", MODELS)
def test_finds_only_norm_layers(make):
    model = make()
    names = [n for n, _ in norm_modules(model)]
    assert names, "no norm layers found"
    assert any(n.endswith("model.norm") for n in names)
    norm_n, total_n = count_parameters(model)
    assert 0 < norm_n < total_n


def test_noise_is_deterministic_and_seed_specific():
    model = tiny_qwen3()
    a = make_noise(model, 7, 0.01)
    b = make_noise(model, 7, 0.01)
    c = make_noise(model, 8, 0.01)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)
    assert all(float(v.abs().max()) == 0.0 for v in make_noise(model, 7, 0.0).values())


@pytest.mark.parametrize("make", MODELS)
def test_zero_noise_gives_identical_universes(make):
    model = make()
    rows = run(model, 0.0)
    assert all(r == rows[0] for r in rows)


@pytest.mark.parametrize("make", MODELS)
def test_same_seed_same_answer(make):
    model = make()
    assert run(model, 0.3) == run(model, 0.3)


@pytest.mark.parametrize("make", MODELS)
def test_noise_makes_universes_differ(make):
    model = make()
    rows = run(model, 1.0, tokens=16)
    assert len({tuple(r) for r in rows}) >= 2


@pytest.mark.parametrize("make", MODELS)
def test_batched_matches_separate_copies(make):
    model = make()
    assert run(model, 0.3, mode="batched") == run(model, 0.3, mode="copies")


@pytest.mark.parametrize("make", MODELS)
def test_model_is_restored_after_batch(make):
    model = make()
    before = {n: m.weight.detach().clone() for n, m in norm_modules(model)}
    forwards = {n: m.forward for n, m in norm_modules(model)}
    run(model, 0.5)
    for n, m in norm_modules(model):
        assert torch.equal(m.weight, before[n])
        assert m.forward == forwards[n]


def test_wrong_batch_size_is_rejected():
    model = tiny_qwen3()
    with universe_batch(model, SEEDS, 0.1):
        with pytest.raises(RuntimeError):
            model(torch.tensor([[1, 2, 3]] * 3))


def test_mean_nll_is_finite():
    model = tiny_qwen3()
    assert mean_nll(model, PROMPT, [1, 2, 3]) > 0
