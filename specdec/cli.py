"""CLI: run a traced speculative decode and dump JSON / HTML.

    python -m specdec.cli --prompt "The key idea is" --gamma 4 \
        --json trace.json --html trace.html
"""
import argparse
import json
import sys

from transformers import AutoModelForCausalLM, AutoTokenizer

from specdec.core import autoregressive_decode, speculative_decode
from specdec.render import render_attention, render_trace


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--attention", action="store_true",
                    help="capture draft/target attention rows and diffs")
    ap.add_argument("--baseline", action="store_true",
                    help="also time plain target-only decoding")
    ap.add_argument("--json", metavar="PATH", help="write full trace JSON")
    ap.add_argument("--html", metavar="PATH", help="write HTML visualization")
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.draft)
    attn = "eager" if args.attention else None
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft, attn_implementation=attn).eval()
    target = AutoModelForCausalLM.from_pretrained(
        args.target, attn_implementation=attn).eval()

    trace = speculative_decode(
        draft, target, tok, args.prompt,
        max_new_tokens=args.max_new_tokens, gamma=args.gamma,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        seed=args.seed, use_cache=not args.no_cache,
        capture_attention=args.attention,
    )
    d = trace.to_dict()
    baseline = None
    if args.baseline:
        baseline = autoregressive_decode(
            target, tok, args.prompt, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            seed=args.seed, use_cache=not args.no_cache,
        )
        d["baseline"] = baseline

    s = d["summary"]
    print(f"output: {trace.output_text!r}")
    print(f"acceptance: {s['accepted']}/{s['proposed']} "
          f"({s['acceptance_rate'] * 100:.0f}%) | "
          f"{s['tokens_per_target_call']:.2f} tokens/target-call | "
          f"{s['tokens_per_s']:.1f} tok/s")
    if baseline:
        print(f"baseline (target-only): {baseline['tokens_per_s']:.1f} tok/s "
              f"-> {s['tokens_per_s'] / max(baseline['tokens_per_s'], 1e-9):.2f}x "
              f"wall-clock")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(d, f, indent=1, default=str)
        print(f"wrote {args.json}")
    if args.html:
        page = render_trace(d, baseline)
        if args.attention:
            page += render_attention(d)
        with open(args.html, "w") as f:
            f.write(page)
        print(f"wrote {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
