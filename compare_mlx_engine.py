#!/usr/bin/env python3
"""Compare the MLX reference kernel with Cactus's shipped Needle engine."""

import argparse
import multiprocessing
import statistics
import time

from needle import Needle
from needle.model.mlx import MLXNeedle, load_tokenizer
from run_mlx_examples import EXAMPLES, validate


def median(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/needle2.pkl")
    parser.add_argument("--example", action="append", choices=[e["key"] for e in EXAMPLES])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def mlx_worker(examples, checkpoint, repeat, max_new_tokens, connection):
    """Run a small batch in a fresh process so Metal peak memory is isolated."""
    tokenizer = load_tokenizer()
    model = MLXNeedle.from_checkpoint(checkpoint, dtype="float16", compile=True)
    first = examples[0]
    model.complete(first["tools"], first["query"], tokenizer, max_new_tokens=1)
    all_rows = {}
    for example in examples:
        rows = []
        for _ in range(repeat):
            result = model.complete(
                example["tools"], example["query"], tokenizer,
                max_new_tokens=max_new_tokens)
            ok, error = validate(example, result["function_calls"], result["error"])
            rows.append({
                "prefill_tps": result["prefill_tps"],
                "decode_tps": result["decode_tps"],
                "peak_ram_mb": result["peak_ram_mb"],
                "wall_ms": result["wall_ms"], "ok": ok, "error": error,
            })
        all_rows[example["key"]] = rows
    connection.send(all_rows)
    connection.close()


def native_worker(examples, repeat, max_new_tokens, connection):
    all_rows = {}
    for example in examples:
        model = Needle(tools=example["tools"])
        rows = []
        for repetition in range(repeat):
            if repetition:
                model.reset()
            started = time.perf_counter()
            result = model.complete(example["query"], max_new_tokens=max_new_tokens)
            wall_ms = 1000 * (time.perf_counter() - started)
            ok, error = validate(
                example, result.get("function_calls") or [], result.get("error"))
            rows.append({
                "prefill_tps": result.get("prefill_tps", 0.0),
                "decode_tps": result.get("decode_tps", 0.0),
                "peak_ram_mb": result.get("peak_ram_mb", 0.0),
                "wall_ms": wall_ms, "ok": ok, "error": error,
            })
        all_rows[example["key"]] = rows
    connection.send(all_rows)
    connection.close()


def main():
    args = parse_args()
    selected = [e for e in EXAMPLES if not args.example or e["key"] in args.example]
    if len(selected) * args.repeat > 13:
        raise SystemExit(
            "Metal is most stable with at most 13 measured MLX runs per process; "
            "use --example to benchmark repeated subsets")
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    native_process = context.Process(
        target=native_worker,
        args=(selected, args.repeat, args.max_new_tokens, child))
    native_process.start()
    native_runs = parent.recv()
    native_process.join()
    if native_process.exitcode != 0:
        raise RuntimeError(f"native worker exited with {native_process.exitcode}")

    results = []
    mlx_runs = {}
    batches = [selected[index:index + 4] for index in range(0, len(selected), 4)]
    for batch in batches:
        parent, child = context.Pipe(duplex=False)
        process = context.Process(
            target=mlx_worker,
            args=(batch, args.checkpoint, args.repeat, args.max_new_tokens, child))
        process.start()
        mlx_runs.update(parent.recv())
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                f"MLX worker exited with {process.exitcode}")

    for example in selected:
        for repetition, mlx_result in enumerate(mlx_runs[example["key"]]):
            results.append({
                "example": example["key"], "label": example["label"],
                "native": native_runs[example["key"]][repetition],
                "mlx": mlx_result,
            })

    print("M4 Pro, 24 GB · identical schemas/queries · median of "
          f"{args.repeat} run(s) per example\n")
    print(f"{'Example':<18} {'Native dec':>11} {'MLX dec':>9} {'speedup':>8} "
          f"{'Native MB':>10} {'MLX MB':>8} {'quality':>10}")
    print("-" * 84)
    for example in selected:
        rows = [row for row in results if row["example"] == example["key"]]
        native_decode = median([row["native"] for row in rows], "decode_tps")
        mlx_decode = median([row["mlx"] for row in rows], "decode_tps")
        native_ram = median([row["native"] for row in rows], "peak_ram_mb")
        mlx_ram = median([row["mlx"] for row in rows], "peak_ram_mb")
        quality = (f"{sum(r['native']['ok'] for r in rows)}/"
                   f"{sum(r['mlx']['ok'] for r in rows)}")
        print(f"{example['label']:<18} {native_decode:>10.1f} {mlx_decode:>8.1f} "
              f"{native_decode / max(mlx_decode, 1e-9):>7.1f}x "
              f"{native_ram:>10.1f} {mlx_ram:>8.1f} {quality:>10}")

    native_rows = [row["native"] for row in results]
    mlx_rows = [row["mlx"] for row in results]
    native_decode, mlx_decode = median(native_rows, "decode_tps"), median(mlx_rows, "decode_tps")
    native_prefill, mlx_prefill = median(native_rows, "prefill_tps"), median(mlx_rows, "prefill_tps")
    native_ram, mlx_ram = median(native_rows, "peak_ram_mb"), median(mlx_rows, "peak_ram_mb")
    native_wall, mlx_wall = median(native_rows, "wall_ms"), median(mlx_rows, "wall_ms")
    print("\nAggregate medians")
    print(f"  prefill: native {native_prefill:.0f} vs MLX {mlx_prefill:.0f} tok/s "
          f"({mlx_prefill / max(native_prefill, 1e-9):.2f}x MLX/native)")
    print(f"  decode:  native {native_decode:.1f} vs MLX {mlx_decode:.1f} tok/s "
          f"({native_decode / max(mlx_decode, 1e-9):.1f}x native/MLX)")
    print(f"  memory:  native {native_ram:.1f} vs MLX {mlx_ram:.1f} MB "
          f"({mlx_ram / max(native_ram, 1e-9):.1f}x MLX/native)")
    print(f"  latency: native {native_wall:.1f} vs MLX {mlx_wall:.1f} ms "
          f"({mlx_wall / max(native_wall, 1e-9):.1f}x MLX/native)")
    print(f"  strict quality runs: native {sum(r['ok'] for r in native_rows)}/{len(native_rows)}, "
          f"MLX {sum(r['ok'] for r in mlx_rows)}/{len(mlx_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
