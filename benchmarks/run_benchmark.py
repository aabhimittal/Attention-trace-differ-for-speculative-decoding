"""Sweep gamma x temperature and report speculative-decoding efficiency.

Runs specdec.core.speculative_decode over the cross product of
gamma in {1,2,4,6,8} and temperature in {0.2,0.8,1.2}, pulling
acceptance_rate, tokens_per_target_call and tokens_per_s out of each
Trace.summary(). Prints a GitHub-flavored markdown table and writes the
full result set as JSON.

    # fast, no real-model downloads (random tiny GPT-2 for both models):
    python benchmarks/run_benchmark.py --tiny --out results.json

    # real models:
    python benchmarks/run_benchmark.py --draft distilgpt2 --target gpt2 \
        --out results.json
"""
import argparse
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from specdec.core import speculative_decode

GAMMAS = [1, 2, 4, 6, 8]
TEMPERATURES = [0.2, 0.8, 1.2]

DEFAULT_PROMPT = "The quick brown fox jumps over the lazy dog and"


def load_tiny(seed: int):
    """Random, untrained tiny GPT-2 for both draft and target.

    Not meant to produce sensible text or realistic acceptance rates —
    it exercises the full speculative-decode code path (cache reuse,
    rollback, resampling) end-to-end in a couple of seconds on CPU with
    only a tokenizer download, no model weights.
    """
    tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    config = GPT2Config(
        vocab_size=tok.vocab_size,
        n_positions=256,
        n_embd=32,
        n_layer=2,
        n_head=2,
    )
    torch.manual_seed(seed)
    draft = GPT2LMHeadModel(config).eval()
    target = GPT2LMHeadModel(config).eval()
    return draft, target, tok


def load_real(draft_name: str, target_name: str):
    # both models must share a vocabulary, so tokenize with the draft's.
    tok = AutoTokenizer.from_pretrained(draft_name)
    draft = AutoModelForCausalLM.from_pretrained(draft_name).eval()
    target = AutoModelForCausalLM.from_pretrained(target_name).eval()
    return draft, target, tok


def run_sweep(draft, target, tok, prompt, max_new_tokens, seed):
    rows = []
    for gamma in GAMMAS:
        for temperature in TEMPERATURES:
            trace = speculative_decode(
                draft, target, tok, prompt,
                max_new_tokens=max_new_tokens, gamma=gamma,
                temperature=temperature, seed=seed,
            )
            s = trace.summary()
            rows.append({
                "gamma": gamma,
                "temperature": temperature,
                "acceptance_rate": s["acceptance_rate"],
                "tokens_per_target_call": s["tokens_per_target_call"],
                "tokens_per_s": s["tokens_per_s"],
                "target_calls": s["target_calls"],
                "tokens_generated": s["tokens_generated"],
                "wall_time_s": s["wall_time_s"],
            })
    return rows


def render_markdown_table(rows) -> str:
    header = (
        "| gamma | temperature | acceptance_rate | tokens/target-call | tokens/s |\n"
        "|---|---|---|---|---|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['gamma']} | {r['temperature']} | {r['acceptance_rate']:.2f} "
            f"| {r['tokens_per_target_call']:.2f} | {r['tokens_per_s']:.1f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tiny", action="store_true",
        help="use a randomly-initialized tiny GPT-2 for draft and target "
             "(fast, downloads only a tokenizer, no real model weights)",
    )
    ap.add_argument("--out", default="results.json", help="path to write JSON results")
    args = ap.parse_args(argv)

    if args.tiny:
        draft, target, tok = load_tiny(args.seed)
    else:
        draft, target, tok = load_real(args.draft, args.target)

    t0 = time.perf_counter()
    rows = run_sweep(draft, target, tok, args.prompt, args.max_new_tokens, args.seed)
    sweep_wall_time_s = time.perf_counter() - t0

    result = {
        "config": {
            "draft": "tiny-random(sshleifer/tiny-gpt2 tokenizer)" if args.tiny else args.draft,
            "target": "tiny-random(sshleifer/tiny-gpt2 tokenizer)" if args.tiny else args.target,
            "prompt": args.prompt,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "tiny": args.tiny,
            "gammas": GAMMAS,
            "temperatures": TEMPERATURES,
        },
        "rows": rows,
        "sweep_wall_time_s": sweep_wall_time_s,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"gamma x temperature sweep: {len(rows)} runs in {sweep_wall_time_s:.1f}s\n")
    print(render_markdown_table(rows))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
