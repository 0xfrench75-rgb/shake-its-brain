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

## Next (in order)

1. **Run the calibration** (Actions → calibrate) and record the band, the slider top and
   the yes/no split in the README. If the split stays near 0% at readable sizes, try the
   plan's fallbacks: a one-word verdict first, or pre-scan seeds that disagree.
2. **Milestone 2 numbers.** Add a `--bench` flag (or `multiverse/bench.py`) that times
   tokens per second and peak memory for `batched` vs `copies` at 4 universes; the plan's
   bar is memory under 1.1× one model.
3. **Universe Codes.** Encode model id, noise bucket and a 32-bit seed as a short base32
   string (e.g. `UNI-7K3Q-MX`) with a round-trip test; needed by milestone 4.
4. **Milestone 4 start.** A small WebSocket server that streams the four universes' tokens,
   and a static page with four panels and the Shake slider (text only, shaders later).
5. Maybe: make `sweep.py` reuse `answer_nlls` so its fluency column costs one pass.
