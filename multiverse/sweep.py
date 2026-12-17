"""Milestone 1: ask four universes one question across a range of noise sizes.

Example (Mac):

    python -m multiverse.sweep --question "Should I quit my job?"

Writes a JSONL file with every answer and a Markdown summary you can read top to bottom.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from .universes import count_parameters, generate_universes, mean_nll

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_SIGMAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
DEFAULT_SEEDS = [1, 2, 3, 4]


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_prompt(tokenizer, question: str, system: str | None) -> torch.Tensor:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    if getattr(tokenizer, "chat_template", None):
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = question
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local path")
    p.add_argument("--question", default="Should I quit my job?")
    p.add_argument("--system", default="Answer in two or three sentences. Take a clear position.")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, help="one seed per universe")
    p.add_argument("--sigmas", type=float, nargs="+", default=DEFAULT_SIGMAS, help="noise sizes to sweep")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--mode", choices=["batched", "copies"], default="batched")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="float32 is the safe default: bfloat16 rounds noise smaller than about 0.004 away",
    )
    p.add_argument("--repeat-check", action="store_true", help="rerun the first noisy size and confirm identical tokens")
    p.add_argument("--out", default="results", help="folder for the JSONL and Markdown files")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    print(f"Loading {args.model} on {device} ({args.dtype}) ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"Loaded as {type(model).__name__}", file=sys.stderr)
    norm_n, total_n = count_parameters(model)
    print(f"Norm weights: {norm_n:,} of {total_n:,} parameters ({100 * norm_n / total_n:.4f}%)", file=sys.stderr)

    prompt = build_prompt(tokenizer, args.question, args.system).to(device)
    eos = model.generation_config.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jsonl_path = out_dir / f"sweep-{stamp}.jsonl"
    md_path = out_dir / f"sweep-{stamp}.md"

    md = [
        f"# Four-seed sweep, {stamp}",
        "",
        f"- Model: `{args.model}` on {device}, {args.dtype}, mode {args.mode}",
        f"- Question: {args.question}",
        f"- System prompt: {args.system}",
        f"- Seeds: {args.seeds}; greedy decoding, max {args.max_new_tokens} new tokens",
        f"- Norm weights shaken: {norm_n:,} of {total_n:,} parameters",
        "",
        "| sigma | distinct answers | worst fluency (NLL) | seconds |",
        "| --- | --- | --- | --- |",
    ]
    details = []

    with jsonl_path.open("w") as fh:
        for sigma in args.sigmas:
            t0 = time.time()
            outs = generate_universes(
                model, prompt, args.seeds, sigma, args.max_new_tokens, args.mode, eos_token_id=eos, pad_token_id=pad
            )
            secs = time.time() - t0
            texts = [tokenizer.decode(o.token_ids, skip_special_tokens=True).strip() for o in outs]
            nlls = [mean_nll(model, prompt, o.token_ids) for o in outs]
            distinct = len({tuple(o.token_ids) for o in outs})
            for o, text, nll in zip(outs, texts, nlls):
                fh.write(json.dumps({"sigma": sigma, "seed": o.seed, "nll": nll, "text": text}) + "\n")
            worst = max((n for n in nlls if not math.isnan(n)), default=float("nan"))
            md.append(f"| {sigma:g} | {distinct} of {len(outs)} | {worst:.2f} | {secs:.1f} |")
            block = [f"## sigma {sigma:g}", ""]
            for o, text, nll in zip(outs, texts, nlls):
                block.append(f"**Seed {o.seed}** (NLL {nll:.2f}): {text}")
                block.append("")
            details.extend(block)
            print(f"sigma {sigma:g}: {distinct} distinct, worst NLL {worst:.2f}, {secs:.1f}s", file=sys.stderr)
            for o, text in zip(outs, texts):
                print(f"  [{o.seed}] {text[:160]}", file=sys.stderr)

    if args.repeat_check:
        noisy = next((s for s in args.sigmas if s > 0), None)
        if noisy is not None:
            a = generate_universes(model, prompt, args.seeds, noisy, args.max_new_tokens, args.mode, eos, pad)
            b = generate_universes(model, prompt, args.seeds, noisy, args.max_new_tokens, args.mode, eos, pad)
            same = [x.token_ids == y.token_ids for x, y in zip(a, b)]
            line = f"Repeat check at sigma {noisy:g}: {'identical' if all(same) else 'DIFFERENT'} ({sum(same)} of {len(same)} seeds)"
            md.extend(["", line])
            print(line, file=sys.stderr)

    md.extend(["", "NLL is the unshaken model's average surprise at each answer; lower reads more fluent.", ""])
    md.extend(details)
    md_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {md_path} and {jsonl_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
