#!/usr/bin/env python3
"""Matched prefill/decode benchmark: shipped Needle versus the M4 CQ backend."""

import argparse
import statistics

from needle import Needle
from needle.model.mlx import load_tokenizer
from needle.model.native_fast import NativeFastNeedle
from run_mlx_examples import EXAMPLES, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="checkpoints/needle2-mixed.cact")
    parser.add_argument("--example", action="append", choices=[e["key"] for e in EXAMPLES])
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    selected = [e for e in EXAMPLES if not args.example or e["key"] in args.example]

    shipped = {}
    for example in selected:
        model = Needle(tools=example["tools"])
        rows = []
        for repetition in range(args.repeat):
            if repetition:
                model.reset()
            result = model.complete(example["query"], max_new_tokens=args.max_new_tokens)
            ok, error = validate(
                example, result.get("function_calls") or [], result.get("error"))
            rows.append((result["prefill_tps"], result["decode_tps"], ok, error))
        shipped[example["key"]] = rows

    tokenizer = load_tokenizer()
    optimized = {}
    with NativeFastNeedle(args.model) as model:
        warm = selected[0]
        model.complete(warm["tools"], warm["query"], tokenizer, max_new_tokens=1)
        for example in selected:
            rows = []
            for _ in range(args.repeat):
                result = model.complete(
                    example["tools"], example["query"], tokenizer,
                    max_new_tokens=args.max_new_tokens)
                ok, error = validate(
                    example, result["function_calls"], result["error"])
                rows.append((result["prefill_tps"], result["decode_tps"], ok, error))
            optimized[example["key"]] = rows

    print("M4 Pro · identical schemas and queries · tokens/second")
    print(f"{'Example':<18} {'prefill native/ours':>23} {'decode native/ours':>23} "
          f"{'quality':>10}")
    print("-" * 80)
    shipped_prefill, optimized_prefill = [], []
    shipped_decode, optimized_decode = [], []
    for example in selected:
        s, o = shipped[example["key"]], optimized[example["key"]]
        sp, op = statistics.median(r[0] for r in s), statistics.median(r[0] for r in o)
        sd, od = statistics.median(r[1] for r in s), statistics.median(r[1] for r in o)
        shipped_prefill.extend(r[0] for r in s)
        optimized_prefill.extend(r[0] for r in o)
        shipped_decode.extend(r[1] for r in s)
        optimized_decode.extend(r[1] for r in o)
        quality = f"{sum(r[2] for r in s)}/{sum(r[2] for r in o)}"
        print(f"{example['label']:<18} {sp:>8.0f}/{op:<8.0f} "
              f"{sd:>8.1f}/{od:<8.1f} {quality:>10}")
    sp, op = statistics.median(shipped_prefill), statistics.median(optimized_prefill)
    sd, od = statistics.median(shipped_decode), statistics.median(optimized_decode)
    print(f"\nOverall prefill: native {sp:.1f}, ours {op:.1f} tok/s "
          f"({(op / sp - 1) * 100:+.1f}%)")
    print(f"Overall decode:  native {sd:.1f}, ours {od:.1f} tok/s "
          f"({(od / sd - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()
