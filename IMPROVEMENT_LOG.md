# Improvement log

Running record of the improvement rounds on the `auto-improve` branch. Each round adds a
dated section: what changed, what was checked, and what comes next. The milestones follow
the Weight-Space Multiverse build plan (1 text proof, 2 batched universes, 3 shake
calibration, 4 browser mirror, 5 voice, 6 banter and demo clip).

## 2026-12-18, round 1

Done:
- **Milestone 3 tools.** `multiverse/calibrate.py` (`run` and `summarize`), 30 prompts in
  `multiverse/prompts.py` (15 yes/no, 15 open), scores in `multiverse/metrics.py`
  (distinct answers, token edit-distance difference, gibberish by NLL rise over the
  prompt's sigma-0 answer, yes/no split) and a suggested slider range.
- **Faster scoring.** `universes.answer_nlls` scores all universes' answers to a prompt in
  one padded batch; a test checks it against `mean_nll` on Qwen3 and the Qwen3.5 hybrid.
- **calibrate workflow.** One CPU job per noise size, merged report committed to
  `calibrations/`. It needs to be on `main` to be started from the Actions tab.
- **README.** Results so far from the two Actions sweeps, the calibration how-to, a roadmap
  with each milestone's status.
- Tests: `tests/test_metrics.py` (pure Python, 11 pass locally), `tests/test_calibrate.py`
  (needs torch; runs in CI).

Not run: the calibration itself (this workspace can't download model weights; it runs on
Actions once the workflow is on `main`).

## 2026-12-18, round 2

Done:
- **Milestone 2 benchmark.** `multiverse/bench.py` measures tokens per second and peak memory
  for `batched` and `copies`, each in its own process, against a process that only loads
  the model. It also estimates the memory of keeping all copies loaded. bfloat16 by default
  (four float32 copies of a 2B model don't fit a 16 GB runner). New **bench** workflow runs
  it on pull requests that change `universes.py` or `bench.py`. Tests: report math, and an
  end-to-end run on a tiny saved Qwen3 (needs torch, runs in CI).
- **Universe Codes.** `multiverse/codes.py`: 1-bit version, 8-bit model tag, 4-bit noise
  bucket (16 sizes, all calibration sizes included), 32-bit seed, in nine Crockford base32
  characters plus a Luhn mod 32 check character, e.g. `UNI-F4R00-00037`. Tests: 500 random
  round trips, every single-character typo rejected, loose typing (case, dashes, O/0, l/1).
- README: milestone 2 and Universe Codes sections, roadmap status.

- **Benchmark result (bench workflow, Qwen3.5-2B bf16, CPU runner).** Batched peak 1.01x one
  model, copies 1.84x (3.53x if all four were kept loaded); batched 1.7x as fast. The first
  run had the yardstick wrong: loading alone memory-maps the weights, so "one model" read
  1,646 MiB for 3,589 MiB of weights and batched looked like 2.65x. The yardstick now runs one
  forward pass first. Runner speed varied ~7x between the two runs; the ratio is what to
  read.

Not run: the calibration (needs the workflow on `main`).

## Next (in order)

1. **Run the calibration** once this branch is on `main` (Actions → calibrate) and record the
   band, the slider top and the yes/no split in the README. If the split stays near 0% at
   readable sizes, try the plan's fallbacks: a one-word verdict first, or pre-scan seeds
   that disagree.
2. **Batched speed.** `universe_batch` runs each norm layer once per universe in a Python
   loop; one broadcast multiply with the stacked weights could make batched decoding
   faster. Check with the bench workflow.
3. **Milestone 4 start.** A small WebSocket server that streams the four universes' tokens,
   and a static page with four panels, the Shake slider and the Universe Code of each panel
   (text only, shaders later).
4. Maybe: make `sweep.py` reuse `answer_nlls` so its fluency column costs one pass.
