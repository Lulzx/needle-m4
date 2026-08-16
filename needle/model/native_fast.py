"""M4-optimized CQ2 Needle decoder built from the public Cactus kernels."""

from __future__ import annotations

import ctypes
import json
import os
import re
import time
from pathlib import Path

from .constrained import SchemaConstraint
from .mlx import load_tokenizer
from .tokenizer import BOS_ID, EOS_ID


class NativeFastNeedle:
    def __init__(self, model_path="checkpoints/needle2-mixed.cact", library_path=None,
                 spin_gemv=True, batched_prefill=True):
        root = Path(__file__).resolve().parents[2]
        self.model_path = str(Path(model_path).resolve())
        library_path = library_path or root / "native/build/libneedle_fast.dylib"
        os.environ.setdefault("CACTUS_NUM_THREADS", "1")
        if spin_gemv:
            os.environ.setdefault("CACTUS_SPIN_GEMV", "1")
        self.lib = ctypes.CDLL(str(library_path))
        self.lib.needle_fast_create.argtypes = [ctypes.c_char_p]
        self.lib.needle_fast_create.restype = ctypes.c_void_p
        self.lib.needle_fast_destroy.argtypes = [ctypes.c_void_p]
        self.lib.needle_fast_reset.argtypes = [ctypes.c_void_p]
        self.lib.needle_fast_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.needle_fast_step.restype = ctypes.c_int
        self.lib.needle_fast_step_allowed.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ]
        self.lib.needle_fast_step_allowed.restype = ctypes.c_int
        self.lib.needle_fast_prefill.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ]
        self.lib.needle_fast_prefill.restype = ctypes.c_int
        self.lib.needle_fast_error.argtypes = [ctypes.c_void_p]
        self.lib.needle_fast_error.restype = ctypes.c_char_p
        self.handle = self.lib.needle_fast_create(self.model_path.encode())
        if not self.handle:
            raise RuntimeError(f"could not load {self.model_path}")
        self.batched_prefill = batched_prefill

    def close(self):
        if getattr(self, "handle", None):
            self.lib.needle_fast_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def reset(self):
        if self.lib.needle_fast_reset(self.handle) != 0:
            raise RuntimeError(self._error())

    def _error(self):
        return self.lib.needle_fast_error(self.handle).decode("utf-8", "replace")

    def _step(self, token, allowed=None):
        if allowed:
            values = (ctypes.c_uint32 * len(allowed))(*allowed)
            result = self.lib.needle_fast_step_allowed(
                self.handle, token, values, len(allowed))
        else:
            result = self.lib.needle_fast_step(self.handle, token)
        if result < 0:
            raise RuntimeError(self._error())
        return result

    def _prefill(self, tokens, allowed=None):
        token_values = (ctypes.c_uint32 * len(tokens))(*tokens)
        if allowed:
            allowed_values = (ctypes.c_uint32 * len(allowed))(*allowed)
            allowed_pointer, allowed_count = allowed_values, len(allowed)
        else:
            allowed_pointer, allowed_count = None, 0
        result = self.lib.needle_fast_prefill(
            self.handle, token_values, len(tokens), allowed_pointer, allowed_count)
        if result < 0:
            raise RuntimeError(self._error())
        return result

    def complete(self, tools, query, tokenizer=None, max_new_tokens=192, system=""):
        self.reset()
        tokenizer = tokenizer or load_tokenizer()
        tools_json = json.dumps(tools, separators=(",", ":"))
        prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        prompt = (prefix + "<|im_start|>user\n<tools>" + tools_json
                  + "</tools>\n" + query + "<|im_end|>\n<|im_start|>assistant\n")
        prompt_ids = [BOS_ID] + tokenizer.encode(prompt)
        constraint = SchemaConstraint(tools, tokenizer)

        prefill_started = time.perf_counter()
        if self.batched_prefill:
            next_token = self._prefill(prompt_ids, constraint.allowed_token_ids())
        else:
            for token in prompt_ids[:-1]:
                self._step(token)
            next_token = self._step(prompt_ids[-1], constraint.allowed_token_ids())
        prefill_seconds = time.perf_counter() - prefill_started

        generated = []
        decode_started = time.perf_counter()
        while len(generated) < max_new_tokens and next_token != EOS_ID:
            generated.append(next_token)
            constraint.update(next_token)
            next_token = self._step(next_token, constraint.allowed_token_ids())
        decode_seconds = time.perf_counter() - decode_started
        text = tokenizer.decode(generated)
        match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
        calls, error = [], None
        if match:
            try:
                parsed = json.loads(match.group(1))
                calls = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError as exc:
                error = f"invalid tool-call JSON: {exc}"
        else:
            error = "model did not emit a complete <tool_call> block"
        return {
            "text": text, "tokens": generated, "function_calls": calls, "error": error,
            "prompt_tokens": len(prompt_ids), "generated_tokens": len(generated),
            "prefill_tps": len(prompt_ids) / prefill_seconds,
            "decode_tps": len(generated) / decode_seconds if decode_seconds else 0.0,
            "wall_ms": 1000 * (prefill_seconds + decode_seconds),
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
