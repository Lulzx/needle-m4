#!/usr/bin/env python3
"""Run every cactuscompute.com/needle example with the M4 CQ2 backend."""

import argparse
import json
import statistics

from needle.model.mlx import load_tokenizer
from needle.model.native_fast import NativeFastNeedle
from run_mlx_examples import EXAMPLES, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="checkpoints/needle2-mixed.cact")
    parser.add_argument("--example", action="append", choices=[e["key"] for e in EXAMPLES])
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    selected = [e for e in EXAMPLES if not args.example or e["key"] in args.example]
    tokenizer = load_tokenizer()
    runs = []
    with NativeFastNeedle(args.model) as model:
        first = selected[0]
        model.complete(first["tools"], first["query"], tokenizer, max_new_tokens=1)
        for example in selected:
            for repetition in range(args.repeat):
                result = model.complete(
                    example["tools"], example["query"], tokenizer,
                    max_new_tokens=args.max_new_tokens)
                ok, validation_error = validate(
                    example, result["function_calls"], result["error"])
                runs.append({
                    "key": example["key"], "label": example["label"],
                    "detail": example["detail"], "repetition": repetition + 1,
                    "query": example["query"], "expected": example["expected"],
                    "actual": [c.get("name") for c in result["function_calls"]],
                    "ok": ok, "validation_error": validation_error, **result,
                })

    summary = {
        "examples": len(selected), "runs": len(runs),
        "passed": sum(row["ok"] for row in runs),
        "median_prefill_tps": statistics.median(row["prefill_tps"] for row in runs),
        "median_decode_tps": statistics.median(row["decode_tps"] for row in runs),
        "device": "Apple M4 Pro CPU, Cactus CQ2 kernels",
    }
    if args.json:
        print(json.dumps({"summary": summary, "runs": runs}, indent=2))
    else:
        for row in runs:
            mark = "PASS" if row["ok"] else "FAIL"
            print(f"{mark:4}  {row['label']:<18} {row['prefill_tps']:7.0f} prefill tok/s  "
                  f"{row['decode_tps']:7.1f} decode tok/s")
            print(f"      expected {row['expected']}  actual {row['actual']}")
            if row["validation_error"]:
                print(f"      error: {row['validation_error']}")
            if args.show_raw:
                print(f"      raw: {row['text']}")
        print(f"\n{summary['passed']}/{summary['runs']} passed · median "
              f"{summary['median_prefill_tps']:.0f} prefill tok/s · "
              f"{summary['median_decode_tps']:.1f} decode tok/s")
    return int(args.strict and summary["passed"] != summary["runs"])


if __name__ == "__main__":
    raise SystemExit(main())
