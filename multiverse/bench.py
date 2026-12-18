"""Milestone 2 numbers: speed and peak memory of four universes, batched vs copies.

    python -m multiverse.bench                       # Qwen/Qwen3.5-2B, 4 universes
    python -m multiverse.bench --model PATH --max-new-tokens 32 --out bench.md

Each measurement runs in its own Python process, so the peak memory of one mode can't
leak into another:

* ``load``    loads the model and runs one forward pass over the prompt: the memory of
              one model in use, the yardstick. (Loading alone isn't enough: the weights
              are memory-mapped, and pages nobody has read yet don't count as resident.)
* ``batched`` one model, one batch row per universe (``universes.universe_batch``).
* ``copies``  one deep copy per universe, made and freed one at a time
              (``generate_universes(mode="copies")``), so its peak is about two models.
              Keeping all four copies loaded, as a naive demo would, needs about
              four models; the report gives that figure from the parameter bytes.

Peak memory is the process's peak resident set size on CPU (Linux/macOS) and
``torch.cuda.max_memory_allocated`` on CUDA. The plan's bar for milestone 2 is batched
peak under 1.1x one model.

bfloat16 is the default here (four float32 copies of a 2B model don't fit a 16 GB
runner). Noise below about 0.004 rounds away in bfloat16, so keep sigma at 0.05 or more.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time

import torch

from .sweep import build_prompt, pick_device
from .universes import generate_universes

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
MODES = ("load", "batched", "copies")


def peak_memory_mb(device: str) -> float:
    """Peak memory of this process so far, in MiB."""
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024  # bytes on macOS, KiB on Linux


def param_mb(model: torch.nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20


@torch.no_grad()
def measure(model, input_ids, seeds, sigma, mode, max_new_tokens, eos=None, pad=None):
    """Time one decode of every universe. Returns new tokens generated and seconds."""
    t0 = time.perf_counter()
    outs = generate_universes(model, input_ids, seeds, sigma, max_new_tokens, mode, eos_token_id=eos, pad_token_id=pad)
    secs = time.perf_counter() - t0
    return sum(len(o.token_ids) for o in outs), secs


def run_single(args) -> dict:
    """One mode, in this process. Prints nothing but the JSON result line."""
    from transformers import AutoModelForCausalLM

    device = pick_device(args.device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(device).eval()
    result = dict(mode=args.single, device=device, dtype=args.dtype, param_mb=round(param_mb(model), 1))
    if args.token_ids:
        ids = torch.tensor([[int(t) for t in args.token_ids.split(",")]])
        eos = pad = None
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        ids = build_prompt(tok, args.question, None)
        eos = model.generation_config.eos_token_id
        pad = tok.pad_token_id
    ids = ids.to(device)
    if args.single == "load":
        with torch.no_grad():
            model(ids)  # touches every weight once
    else:
        # A short warm-up so one-time setup isn't counted as decoding time.
        measure(model, ids, args.seeds, args.sigma, args.single, 2, eos, pad)
        tokens, secs = measure(model, ids, args.seeds, args.sigma, args.single, args.max_new_tokens, eos, pad)
        result.update(tokens=tokens, seconds=round(secs, 3), tokens_per_s=round(tokens / secs, 2))
    result["peak_mb"] = round(peak_memory_mb(device), 1)
    return result


def report(results: dict, args) -> str:
    load = results["load"]["peak_mb"]
    lines = [
        "# Milestone 2 benchmark",
        "",
        f"- Model: `{args.model}`, {results['load']['dtype']} on {results['load']['device']}",
        f"- Universes: {len(args.seeds)} (seeds {args.seeds}), sigma {args.sigma}, "
        f"{args.max_new_tokens} new tokens each, greedy",
        f"- Parameters: {results['load']['param_mb']:.0f} MiB",
        "",
        "| mode | tokens/s (all universes) | peak memory MiB | vs one model |",
        "| --- | --- | --- | --- |",
        f"| load only | - | {load:.0f} | 1.00x |",
    ]
    for mode in ("batched", "copies"):
        r = results[mode]
        lines.append(f"| {mode} | {r['tokens_per_s']:.1f} | {r['peak_mb']:.0f} | {r['peak_mb'] / load:.2f}x |")
    naive = load + (len(args.seeds) - 1) * results["load"]["param_mb"]
    ratio = results["batched"]["peak_mb"] / load
    lines += [
        f"| copies, all kept loaded (estimate) | - | {naive:.0f} | {naive / load:.2f}x |",
        "",
        f"Batched peak is {ratio:.2f}x one model: "
        + ("meets the plan's bar of under 1.1x." if ratio < 1.1 else "misses the plan's bar of under 1.1x."),
        f"Batched decodes {results['batched']['tokens_per_s'] / results['copies']['tokens_per_s']:.1f}x as fast as copies.",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local path")
    p.add_argument("--question", default="Should I quit my job?")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--token-ids", default="", help="comma-separated prompt ids, skips the tokenizer (for tests)")
    p.add_argument("--out", default="", help="write the Markdown report here too")
    p.add_argument("--single", choices=MODES, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def child_argv(args, mode: str) -> list[str]:
    argv = [sys.executable, "-m", "multiverse.bench", "--single", mode, "--model", args.model,
            "--question", args.question, "--sigma", str(args.sigma), "--max-new-tokens", str(args.max_new_tokens),
            "--device", args.device, "--dtype", args.dtype, "--seeds", *map(str, args.seeds)]
    if args.token_ids:
        argv += ["--token-ids", args.token_ids]
    return argv


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.single:
        print(json.dumps(run_single(args)))
        return 0
    results = {}
    for mode in MODES:
        print(f"Measuring {mode} ...", file=sys.stderr)
        out = subprocess.run(child_argv(args, mode), capture_output=True, text=True)
        if out.returncode != 0:
            sys.stderr.write(out.stderr)
            raise SystemExit(f"{mode} run failed")
        results[mode] = json.loads(out.stdout.strip().splitlines()[-1])
    md = report(results, args)
    print(md)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
