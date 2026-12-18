"""Milestone 3: calibrate the Shake slider on 30 prompts, 8 seeds and a range of noise sizes.

Run everything on one machine:

    python -m multiverse.calibrate run --out calibrations

Or split the noise sizes across machines (the GitHub Actions workflow does this) and
merge afterwards:

    python -m multiverse.calibrate run --sigmas 0 --out part0
    python -m multiverse.calibrate run --sigmas 0.1 --out part1
    python -m multiverse.calibrate summarize part0/*.jsonl part1/*.jsonl --out calibrations

`run` writes one JSONL line per answer. `summarize` turns any set of those files into a
Markdown report with one row per noise size and a suggested slider range. The scores are
explained in multiverse/metrics.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_SIGMAS = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
DEFAULT_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]


def run(args) -> Path:
    import torch

    from .prompts import all_prompts
    from .sweep import build_prompt, pick_device
    from .universes import answer_nlls, generate_universes
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(args.device)
    print(f"Loading {args.model} on {device} ({args.dtype}) ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(device).eval()
    eos = model.generation_config.eos_token_id
    pad = tokenizer.pad_token_id
    score_pad = pad if pad is not None else 0

    prompts = all_prompts()
    if args.limit:
        # Keep the yes/no and open halves balanced when trimming.
        yn = [p for p in prompts if p[1] == "yesno"][: (args.limit + 1) // 2]
        op = [p for p in prompts if p[1] == "open"][: args.limit // 2]
        prompts = yn + op

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "-".join(f"{s:g}" for s in args.sigmas)
    path = out_dir / f"calib-{time.strftime('%Y%m%d-%H%M%S')}-s{tag}.jsonl"
    t_start = time.time()
    with path.open("w") as fh:
        for sigma in args.sigmas:
            t0 = time.time()
            for pid, kind, system, question in prompts:
                ids = build_prompt(tokenizer, question, system).to(device)
                outs = generate_universes(
                    model, ids, args.seeds, sigma, args.max_new_tokens, "batched", eos_token_id=eos, pad_token_id=pad
                )
                nlls = answer_nlls(model, ids, [o.token_ids for o in outs], score_pad)
                for o, nll in zip(outs, nlls):
                    text = tokenizer.decode(o.token_ids, skip_special_tokens=True).strip()
                    fh.write(
                        json.dumps(
                            {
                                "model": args.model,
                                "sigma": sigma,
                                "prompt_id": pid,
                                "kind": kind,
                                "question": question,
                                "seed": o.seed,
                                "token_ids": o.token_ids,
                                "text": text,
                                "nll": nll,
                            }
                        )
                        + "\n"
                    )
                fh.flush()
            print(f"sigma {sigma:g}: {len(prompts)} prompts in {time.time() - t0:.0f}s", file=sys.stderr)
    print(f"Wrote {path} ({time.time() - t_start:.0f}s)", file=sys.stderr)
    return path


def load_records(paths) -> list[dict]:
    records = []
    for p in paths:
        with open(p) as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def summarize(paths, out: str, delta: float, max_gibberish: float) -> Path:
    from . import metrics

    records = load_records(paths)
    if not records:
        raise SystemExit("no records to summarize")
    universes = len({r["seed"] for r in records})
    rows = metrics.summarize(records, delta)
    rec = metrics.recommend(rows, universes, max_gibberish)
    models = sorted({r.get("model", "?") for r in records})

    def fmt(x):
        return "none found" if x is None else f"{x:g}"

    lines = [
        "# Shake calibration (milestone 3)",
        "",
        f"- Model: {', '.join(f'`{m}`' for m in models)}",
        f"- {len({r['prompt_id'] for r in records})} prompts, {universes} seeds, {len(rows)} noise sizes, "
        f"{len(records)} answers",
        f"- Gibberish: NLL more than {delta:g} above the prompt's sigma-0 answer; limit {max_gibberish:.0%}",
        "",
        "## Suggested slider",
        "",
        f"- **Low end (universes clearly differ):** sigma {fmt(rec.low)}",
        f"- **Top of the slider (last size under the gibberish limit):** sigma {fmt(rec.high)}",
        f"- **Most yes/no disagreement while readable:** sigma {fmt(rec.best_split)}",
        "",
        "## By noise size",
        "",
        *metrics.markdown_table(rows, universes),
        "",
        "- **distinct:** different answers per prompt, out of the seed count.",
        "- **difference:** mean token edit distance between two universes' answers, 0 to 1.",
        "- **gibberish:** share of answers the unshaken model finds much less fluent than its own.",
        "- **yes/no split:** share of yes/no prompts where readable universes answered both yes and no.",
        "",
        "## Sample answers",
        "",
    ]
    by_key = {}
    for r in records:
        by_key.setdefault((r["prompt_id"], float(r["sigma"])), []).append(r)
    sample_prompt = sorted({r["prompt_id"] for r in records})[0]
    for sigma in sorted({float(r["sigma"]) for r in records}):
        rows_here = sorted(by_key.get((sample_prompt, sigma), []), key=lambda r: r["seed"])
        if not rows_here:
            continue
        lines.append(f"### sigma {sigma:g}: {rows_here[0].get('question', sample_prompt)}")
        lines.append("")
        for r in rows_here:
            lines.append(f"- seed {r['seed']} (NLL {r['nll']:.2f}): {r['text'][:200]}")
        lines.append("")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "summary.md"
    md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {md}", file=sys.stderr)
    return md


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate and score answers")
    r.add_argument("--model", default="Qwen/Qwen3.5-2B")
    r.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    r.add_argument("--sigmas", type=float, nargs="+", default=DEFAULT_SIGMAS)
    r.add_argument("--limit", type=int, default=0, help="use only this many prompts (0 = all 30)")
    r.add_argument("--max-new-tokens", type=int, default=40)
    r.add_argument("--device", default="auto")
    r.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    r.add_argument("--out", default="calibrations")
    r.add_argument("--no-summary", action="store_true", help="skip the Markdown summary (for split runs)")

    s = sub.add_parser("summarize", help="merge JSONL files into a Markdown report")
    s.add_argument("files", nargs="+")
    s.add_argument("--out", default="calibrations")

    for q in (r, s):
        q.add_argument("--delta", type=float, default=1.0, help="NLL rise that counts as gibberish")
        q.add_argument("--max-gibberish", type=float, default=0.10, help="gibberish share allowed on the slider")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.cmd == "run":
        path = run(args)
        if not args.no_summary:
            summarize([path], args.out, args.delta, args.max_gibberish)
    else:
        summarize(args.files, args.out, args.delta, args.max_gibberish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
