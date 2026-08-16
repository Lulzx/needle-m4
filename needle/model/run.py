import os
import pickle
import re
import sys

import numpy as np

from .tokenizer import get_tokenizer
from .architecture import SimpleAttentionNetwork, TransformerConfig

CHECKPOINT_FORMAT_VERSION = 2


def average_checkpoints(paths, out):
    acc, meta, steps = None, None, []

    def add(dst, src, scale):
        for k, v in src.items():
            if isinstance(v, dict):
                add(dst.setdefault(k, {}), v, scale)
            else:
                arr = np.asarray(v, np.float32) * scale
                dst[k] = dst[k] + arr if k in dst else arr

    scale = 1.0 / len(paths)
    for p in paths:
        with open(p, "rb") as f:
            ckpt = pickle.load(f)
        if ckpt.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"{p} is not a format-v{CHECKPOINT_FORMAT_VERSION} checkpoint")
        acc = acc if acc is not None else {}
        add(acc, ckpt["params"], scale)
        meta = ckpt
        steps.append(ckpt.get("step"))

    def to_fp16(t):
        return {k: to_fp16(v) if isinstance(v, dict) else v.astype(np.float16)
                for k, v in t.items()}

    with open(out, "wb") as f:
        pickle.dump({
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "params": to_fp16(acc),
            "config": meta["config"],
            "step": meta.get("step"),
            "run": {**(meta.get("run") or {}), "averaged_from": steps},
        }, f)
    print(f"Averaged {len(paths)} checkpoints (steps {steps}) -> {out}")


def head_output_name(checkpoint, suffix):
    stem = os.path.splitext(os.path.basename(checkpoint))[0]
    stem = re.sub(r"_step_\d+$", "", stem)
    return f"{stem}_{suffix}"


def load_checkpoint(path, return_run=False):
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        from .tokenizer import HF_REPO
        print(f"  {'fetch':<9} {path}  downloading from Hugging Face", flush=True)
        rel = os.path.normpath(path).replace(os.sep, "/")
        names = []
        if not os.path.isabs(path):
            names.append(rel if rel.startswith("checkpoints/") else "checkpoints/" + rel)
        flat = "checkpoints/" + os.path.basename(path)
        if flat not in names:
            names.append(flat)
        err = None
        for name in names:
            try:
                path = hf_hub_download(HF_REPO, name, repo_type="model", local_dir=".")
                break
            except EntryNotFoundError as e:
                err = e
        else:
            raise err
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    version = ckpt.get("format_version") if isinstance(ckpt, dict) else None
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"{path} is not a format-v{CHECKPOINT_FORMAT_VERSION} checkpoint "
            f"(got format_version={version!r}). Old encoder-decoder/tool-calling "
            f"checkpoints are incompatible with this branch."
        )
    config = ckpt["config"]
    if isinstance(config, dict):
        config = TransformerConfig(**config)
    if return_run:
        return ckpt["params"], config, ckpt.get("run") or {}
    return ckpt["params"], config


def batch_generate(model, params, tokenizer, prompts, max_new_tokens=96,
                   return_signals=False):
    """Generate a batch with one prompt prefill and incremental KV-cached decode.

    The previous implementation ran ``model.apply`` over the entire padded
    sequence once per generated token (and referenced a missing ``BUF_BUCKET``
    constant).  The cached rollout projects the prompt once, then evaluates only
    one token per step while retaining the historical return contract.
    """
    if not prompts:
        return []

    from .decode import batched_generate

    texts, token_ids, logprobs, entropies = batched_generate(
        model.config, params, tokenizer, prompts,
        max_new_tokens=max_new_tokens,
        return_entropies=True,
    )
    if not return_signals:
        return texts

    out = []
    for text, tokens, token_logprobs, token_entropies in zip(
            texts, token_ids, logprobs, entropies):
        probs = np.exp(np.asarray(token_logprobs, dtype=np.float64)).tolist()
        out.append({
            "text": text,
            "tokens": tokens,
            "token_probs": probs,
            "token_entropies": token_entropies,
            "min_prob": min(probs) if probs else 0.0,
            "mean_logprob": float(np.mean(token_logprobs)) if token_logprobs else float("-inf"),
            "max_entropy": max(token_entropies) if token_entropies else 0.0,
        })
    return out


def generate(model, params, tokenizer, prompt, max_new_tokens=256, temperature=0.0,
             seed=0, stream=True):
    from .decode import batched_generate

    texts, _, _ = batched_generate(
        model.config, params, tokenizer, [prompt],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
    )
    text = texts[0]
    if stream:
        # The optimized rollout remains on-device until it completes.  Emitting
        # once avoids a device synchronization and a tokenizer pass per token.
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    return text


def main(args):
    params, config = load_checkpoint(args.checkpoint)
    model = SimpleAttentionNetwork(config)
    tokenizer = get_tokenizer(config.vocab_size)

    prompt = args.prompt or "The most surprising thing about"
    print(f"prompt: {prompt!r}")
    generate(
        model, params, tokenizer, prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )
