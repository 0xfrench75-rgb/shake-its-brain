# Shake Its Brain

A Weight-Space Multiverse experiment.

One small language model, four "universes". Each universe is the same model with a tiny,
seeded nudge added to its normalization-layer weights, which are under 0.01% of all
parameters. Decoding is greedy with no temperature, so every difference between the four
answers comes from the weights, and a universe is fully described by its seed.

This repo is milestone 1 of the build: a text-only test that asks four seeds the same
question and sweeps the noise size, to find the band where the universes disagree but still
make sense. The idea follows arXiv 2612.27227 (Dec 2026), which reports that norm-only weight
noise with greedy decoding recovers most of the variety of token sampling.

## What it checks

- **Zero noise:** all four universes give the same answer.
- **Same seed:** rerunning a seed gives the same tokens.
- **Some noise size:** three or four different answers that still read well.

## Run it

Needs Python 3.10 or newer. On a Mac with Apple silicon it runs on the GPU (MPS); otherwise CPU.

```bash
git clone https://github.com/0xfrench75-rgb/shake-its-brain.git
cd shake-its-brain
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m multiverse.sweep --question "Should I quit my job?" --repeat-check
```

The first run downloads Qwen3.5-2B, a few GB. Loaded in float32, 2 billion parameters take
roughly 8 to 9 GB of memory. For a quick try on a smaller machine use a smaller model:

```bash
python -m multiverse.sweep --model Qwen/Qwen3-0.6B --repeat-check
```

Useful flags:

| Flag | Default | What it does |
| --- | --- | --- |
| `--sigmas` | `0 0.001 0.002 0.005 0.01 0.02 0.05 0.1 0.2` | noise sizes to try |
| `--seeds` | `1 2 3 4` | one seed per universe |
| `--mode` | `batched` | `batched` runs all universes as one batch; `copies` uses one model copy per universe (slower, reference) |
| `--dtype` | `float32` | keep float32: bfloat16 rounds noise below about 0.004 away |
| `--max-new-tokens` | `80` | answer length |
| `--out` | `results` | where the JSONL and Markdown files go |

## Read the results

Each run writes `results/sweep-<time>.md` and a matching `.jsonl`. The Markdown starts with
one line per noise size:

| sigma | distinct answers | worst fluency (NLL) | seconds |
| --- | --- | --- | --- |

- **distinct answers** counts how many of the four token sequences differ.
- **worst fluency (NLL)** is the unshaken model's average surprise at the least fluent of the
  four answers. Compare it with the sigma 0 row: close to it means readable, a jump of a few
  points means at least one universe has drifted into nonsense.

The band you want is the smallest sigma with 3 or 4 distinct answers, up to the last sigma
before the NLL jumps. Below the table, every answer is printed per sigma, so read those too:
the number only flags gibberish, it can't tell you whether the four takes are interesting.

## How the noise works

- Every module whose class name contains `Norm` and that has a `weight` gets noise: the
  per-layer RMSNorms, the gated norm inside each Gated DeltaNet layer, the q/k norms and the
  final norm.
- Noise is isotropic Gaussian with standard deviation sigma, drawn on the CPU from
  `torch.Generator().manual_seed(seed)`, so a seed gives the same noise on any machine.
- It is added to the weight as stored. Qwen3.5 stores most norm gains as an offset from 1
  (`(1 + weight)`) and the gated norm as the gain itself; adding sigma to either moves the
  effective gain by the same amount, so one sigma means the same thing across layers.
- In `batched` mode each norm layer is patched so batch row `u` uses `base + noise(seed_u)`.
  The tests check that this matches the `copies` mode token for token.

## Tests

```bash
pytest
```

The tests build tiny, randomly initialized Qwen3, Qwen3-Next and Qwen3.5 models, so they need
no download. They cover zero-noise agreement, seed determinism, batched-versus-copies
equality, that the model is restored afterwards, and an end-to-end sweep run.

## License

MIT
