# Shake Its Brain

A Weight-Space Multiverse experiment.

One small language model, four "universes". Each universe is the same model with a tiny,
seeded nudge added to its normalization-layer weights, which are under 0.01% of all
parameters. Decoding is greedy with no temperature, so every difference between the four
answers comes from the weights, and a universe is fully described by its seed.

This repo started as milestone 1 of the build: a text-only test that asks four seeds the same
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

## Results so far

Two CPU sweeps on GitHub Actions (Qwen3.5-2B, float32, one question, 4 seeds; full answers
in [`sweeps/`](sweeps/)):

| sigma | what happened |
| --- | --- |
| 0 to 0.005 | all four identical |
| 0.01 to 0.02 | answers start to split, openings still near-identical |
| 0.05 to 0.1 | four different, fluent answers (worst NLL 0.76 and 0.72, vs 0.67 at zero) |
| 0.2 | still readable, first awkward phrase (NLL up to 1.11) |
| 0.3 | breaks: one universe switches to Chinese (NLL 3.28) |
| 0.5 and up | broken English, then gibberish |

So the readable-but-different band is about **0.05 to 0.2**, with 0.1 a good default.
Both repeat checks (at 0.001 and 0.3) gave identical tokens. All four universes leaned the same way on the
question ("only quit if..."), which is why milestone 3 measures stance on yes/no questions.

## Milestone 3: calibrate the Shake slider

One question is not enough to set a slider. `multiverse.calibrate` asks 30 prompts (15
yes/no, 15 open) in 8 universes at each noise size and scores the answers:

- **distinct:** how many of the 8 answers differ;
- **difference:** token edit distance between two universes' answers, 0 to 1;
- **gibberish:** share of answers the unshaken model finds much less fluent than its own
  answer to the same prompt (NLL more than 1.0 higher);
- **yes/no split:** share of yes/no prompts where readable universes answered both yes and no.

It ends with a suggested slider range: the first noise size where the universes clearly
differ, and the last one under 10% gibberish.

```bash
python -m multiverse.calibrate run                      # everything, one machine
python -m multiverse.calibrate run --limit 6 --sigmas 0 0.1 0.2 --model Qwen/Qwen3-0.6B   # quick try
```

The full run is 1,920 answers, a few hours on a laptop CPU. The **calibrate** workflow in
GitHub Actions runs each noise size as its own job in parallel and commits the merged
report to `calibrations/`; start it from the Actions tab. Split runs can be merged by hand
with `python -m multiverse.calibrate summarize part*/*.jsonl`.

## Milestone 2: speed and memory

```bash
python -m multiverse.bench                                  # Qwen3.5-2B, 4 universes, bfloat16
python -m multiverse.bench --model Qwen/Qwen3-0.6B --out bench.md
```

Each mode runs in its own process: loading the model only (the yardstick), `batched`, and
`copies`. The report gives tokens per second across the four universes and peak memory
against one loaded model; the plan's bar is batched under 1.1x. The **bench** workflow runs
it on GitHub's CPU runners for pull requests that change the universe code.

First run, Qwen3.5-2B in bfloat16 on a GitHub CPU runner, 4 universes at sigma 0.1, 32 new
tokens each (Dec 18):

| mode | tokens/s, all universes | peak memory | vs one model |
| --- | --- | --- | --- |
| one model (load + one forward pass) | - | 4,250 MiB | 1.00x |
| batched | 2.1 | 4,307 MiB | **1.01x** |
| copies, one at a time | 1.3 | 7,807 MiB | 1.84x |
| copies, all four kept loaded (estimate) | - | 15,018 MiB | 3.53x |

Batched meets the plan's memory bar with room to spare and decodes 1.7x as fast as copies.
Speed on shared runners varies a lot between runs (an earlier run of the same code gave
15.3 vs 6.5 tokens/s, 2.3x), so read the speed ratio, not the absolute numbers.

## Universe Codes

Every universe has a short code that rebuilds it exactly, for sharing and for the browser
mirror's URLs:

```python
from multiverse import codes
codes.encode("Qwen/Qwen3.5-2B", 0.1, 3)        # 'UNI-F4R00-00037'
codes.decode(code, known_models=["Qwen/Qwen3.5-2B"])
```

It packs a model tag, the noise size (one of 16 fixed sizes, including every calibration
size) and a 32-bit seed into ten characters of Crockford base32, with a check character
that catches any single mistyped character.

## Roadmap

1. Text proof: four seeds, one question, a noise sweep. **Done** (results above).
2. One batch of four with per-row norm weights. **Built:** the default `batched` mode, tested
   token for token against separate copies. **Done:** 1.01x the memory of one model, 1.7x as
   fast as copies (numbers above).
3. Shake calibration on 30 prompts. **Tools ready**, waiting for a run.
4. Browser mirror: four shader panels, streamed text, the Shake slider, Universe Codes in the URL.
   Universe Codes are done (`multiverse.codes`).
5. Voice: speech in, a different voice per universe, barge-in.
6. Banter rounds and the demo clip.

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
equality, that the model is restored afterwards, end-to-end sweep and calibration runs, the
batched fluency scorer against the one-at-a-time one, and the calibration scores on
hand-made answers, Universe Code round trips and typo detection, and the benchmark's report
on a tiny saved model.

## License

MIT
