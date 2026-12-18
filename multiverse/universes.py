"""Four universes from one model: seeded noise on the normalization weights only.

A "universe" is the same model with a small, seeded Gaussian nudge added to every
normalization layer's weight (RMSNorm, LayerNorm, gated RMSNorm, q/k norms). Decoding is
greedy, so the only source of difference between universes is the weights.

Two ways to run the universes:

* ``batched`` (default): one model in memory, one batch row per universe. Every norm layer
  is patched so row ``u`` of the batch sees ``base_weight + noise_u``.
* ``copies``: one deep copy of the model per universe, noise baked into the copy. Slower and
  heavier, kept as the reference that the batched path must match exactly.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import nn


def norm_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Every normalization layer that owns a ``weight`` parameter, in a fixed order.

    A layer counts when its class name contains "Norm" (RMSNorm, LayerNorm,
    Qwen3NextRMSNormGated, ...) and it has a ``weight`` parameter. The order is
    ``named_modules`` order, which is stable for a given architecture, so a seed always maps
    to the same noise.
    """
    found = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if "Norm" in type(module).__name__ and isinstance(weight, nn.Parameter):
            found.append((name, module))
    return found


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (norm weight parameters, all parameters)."""
    norm = sum(m.weight.numel() for _, m in norm_modules(model))
    total = sum(p.numel() for p in model.parameters())
    return norm, total


def make_noise(model: nn.Module, seed: int, sigma: float) -> dict[str, torch.Tensor]:
    """Seeded noise for every norm weight, built on the CPU so every device gets the same numbers.

    The noise is isotropic Gaussian with standard deviation ``sigma``, added to the weight
    as stored. That stays meaningful whether a model stores its gain directly (gain ~ 1) or as
    an offset from 1 (Qwen3-Next style ``(1 + weight)``), because adding to the offset adds
    the same amount to the gain.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = {}
    for name, module in norm_modules(model):
        w = module.weight
        eps = torch.randn(w.shape, generator=gen, dtype=torch.float32)
        noise[name] = (eps * float(sigma)).to(device=w.device, dtype=w.dtype)
    return noise


@contextmanager
def universe_batch(model: nn.Module, seeds: Sequence[int], sigma: float) -> Iterator[None]:
    """Patch every norm layer so batch row ``u`` runs with ``base + noise(seeds[u])``.

    The batch size must equal ``len(seeds)``. Inputs whose leading dimension is a multiple of
    the universe count (for example a gated norm that flattens ``[batch, tokens, heads, dim]``
    to ``[batch * tokens * heads, dim]``) are split into that many equal, contiguous chunks,
    which keeps one chunk per batch row because batch is the outermost dimension.
    """
    n = len(seeds)
    noises = [make_noise(model, s, sigma) for s in seeds]
    patched = []
    for name, module in norm_modules(model):
        base = module.weight.data
        stacked = torch.stack([base + nz[name] for nz in noises])  # [U, *weight.shape]
        original_forward = module.forward

        def forward(*args, __m=module, __orig=original_forward, __w=stacked, __base=base, **kwargs):
            x = args[0]
            lead = x.shape[0]
            if lead % n != 0:
                raise RuntimeError(
                    f"norm input leading dim {lead} is not a multiple of {n} universes; "
                    "run one prompt per call, repeated once per universe"
                )
            step = lead // n
            outs = []
            try:
                for u in range(n):
                    sl = slice(u * step, (u + 1) * step)
                    chunk_args = [a[sl] if torch.is_tensor(a) and a.shape[:1] == x.shape[:1] else a for a in args]
                    chunk_kwargs = {
                        k: (v[sl] if torch.is_tensor(v) and v.shape[:1] == x.shape[:1] else v)
                        for k, v in kwargs.items()
                    }
                    __m.weight.data = __w[u]
                    outs.append(__orig(*chunk_args, **chunk_kwargs))
            finally:
                __m.weight.data = __base
            return torch.cat(outs, dim=0)

        module.forward = forward
        patched.append((module, original_forward, base))
    try:
        yield
    finally:
        for module, original_forward, base in patched:
            module.forward = original_forward
            module.weight.data = base


def noisy_copy(model: nn.Module, seed: int, sigma: float) -> nn.Module:
    """A deep copy of ``model`` with the seed's noise added to its norm weights."""
    clone = copy.deepcopy(model)
    noise = make_noise(clone, seed, sigma)
    with torch.no_grad():
        for name, module in norm_modules(clone):
            module.weight.add_(noise[name])
    return clone


@dataclass
class UniverseOutput:
    seed: int
    token_ids: list[int]


@torch.no_grad()
def generate_universes(
    model: nn.Module,
    input_ids: torch.Tensor,
    seeds: Sequence[int],
    sigma: float,
    max_new_tokens: int = 80,
    mode: str = "batched",
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
) -> list[UniverseOutput]:
    """Greedy-decode one prompt in every universe and return the new tokens per seed.

    ``input_ids`` is one prompt, shape ``[1, T]``. No sampling and no temperature: with
    ``sigma == 0`` every universe returns the same tokens.
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must be one prompt with shape [1, T]")
    if mode not in ("batched", "copies"):
        raise ValueError("mode must be 'batched' or 'copies'")
    prompt_len = input_ids.shape[1]
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id if pad_token_id is not None else eos_token_id_first(eos_token_id),
    )
    # Drop sampling settings that a model's generation_config may carry, so greedy is greedy.
    for key in ("temperature", "top_p", "top_k"):
        gen_kwargs[key] = None

    if mode == "batched":
        batch = input_ids.repeat(len(seeds), 1)
        mask = torch.ones_like(batch)
        with universe_batch(model, seeds, sigma):
            out = model.generate(batch, attention_mask=mask, **gen_kwargs)
        rows = [trim(out[i, prompt_len:].tolist(), eos_token_id, pad_token_id) for i in range(len(seeds))]
    else:
        rows = []
        for seed in seeds:
            clone = noisy_copy(model, seed, sigma)
            out = clone.generate(input_ids, attention_mask=torch.ones_like(input_ids), **gen_kwargs)
            rows.append(trim(out[0, prompt_len:].tolist(), eos_token_id, pad_token_id))
            del clone
    return [UniverseOutput(seed=s, token_ids=r) for s, r in zip(seeds, rows)]


def eos_token_id_first(eos: int | list[int] | None) -> int | None:
    if isinstance(eos, (list, tuple)):
        return eos[0] if eos else None
    return eos


def trim(tokens: list[int], eos: int | list[int] | None, pad: int | None) -> list[int]:
    """Cut a generated row at its first end-of-sequence token (batched rows get padded after it)."""
    stops = set(eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else []))
    if pad is not None:
        stops.add(pad)
    for i, t in enumerate(tokens):
        if t in stops:
            return tokens[:i]
    return tokens


@torch.no_grad()
def mean_nll(model: nn.Module, prompt_ids: torch.Tensor, answer_ids: list[int]) -> float:
    """Average negative log-likelihood of an answer under the unshaken model (lower = more fluent).

    A cheap gibberish detector: a universe that has drifted into nonsense gets a high score
    from the model it came from.
    """
    if not answer_ids:
        return float("nan")
    ans = torch.tensor([answer_ids], device=prompt_ids.device, dtype=prompt_ids.dtype)
    ids = torch.cat([prompt_ids, ans], dim=1)
    logits = model(ids).logits[0, prompt_ids.shape[1] - 1 : -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    picked = logp.gather(1, ans[0].unsqueeze(1)).squeeze(1)
    return float(-picked.mean())


@torch.no_grad()
def answer_nlls(
    model: nn.Module, prompt_ids: torch.Tensor, answers: Sequence[list[int]], pad_token_id: int = 0
) -> list[float]:
    """``mean_nll`` for several answers to one prompt, scored in a single padded batch.

    Answers are right-padded, so every answer's tokens sit at the same positions they would
    alone; padding is masked out and never scored. Empty answers score NaN.
    """
    scores = [float("nan")] * len(answers)
    live = [i for i, a in enumerate(answers) if a]
    if not live:
        return scores
    plen = prompt_ids.shape[1]
    longest = max(len(answers[i]) for i in live)
    ids = torch.full((len(live), plen + longest), pad_token_id, dtype=prompt_ids.dtype, device=prompt_ids.device)
    mask = torch.zeros_like(ids)
    for row, i in enumerate(live):
        a = torch.tensor(answers[i], dtype=prompt_ids.dtype, device=prompt_ids.device)
        ids[row, :plen] = prompt_ids[0]
        ids[row, plen : plen + len(a)] = a
        mask[row, : plen + len(a)] = 1
    logits = model(ids, attention_mask=mask).logits[:, plen - 1 : -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    targets = ids[:, plen:]
    picked = logp.gather(2, targets.unsqueeze(2)).squeeze(2)
    valid = mask[:, plen:].bool()
    for row, i in enumerate(live):
        scores[i] = float(-picked[row][valid[row]].mean())
    return scores
