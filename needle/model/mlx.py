"""MLX inference for Needle 2 on Apple silicon.

This is the editable reference-checkpoint path.  The packaged ``Needle`` API
continues to use the smaller CQ2 native engine; this module loads the official
FP16 training checkpoint and runs it on the Apple GPU with a KV cache, MLX's
fused grouped-query attention, and its fused Walsh-Hadamard transform.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
ENGRAM_CONV_TAPS = 4
ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193


@dataclass(frozen=True)
class MLXConfig:
    vocab_size: int = 8192
    d_model: int = 512
    attn_dim: int = 512
    num_heads: int = 8
    num_kv_heads: int = 4
    num_layers: int = 27
    max_seq_len: int = 2048
    rope_theta: float = 100000.0
    engram_orders: tuple = (2, 3)
    engram_heads: int = 0
    engram_slots: int = 8192
    engram_layers: tuple = (2, 15)
    mhc_lanes: int = 4

    @classmethod
    def from_dict(cls, raw):
        values = {name: raw[name] for name in cls.__dataclass_fields__ if name in raw}
        values["engram_orders"] = tuple(values.get("engram_orders", (2, 3)))
        values["engram_layers"] = tuple(values.get("engram_layers", (2, 15)))
        values["attn_dim"] = values.get("attn_dim") or values.get("d_model", 512)
        return cls(**values)


def _to_mlx(tree, dtype):
    if isinstance(tree, dict):
        return {key: _to_mlx(value, dtype) for key, value in tree.items()}
    array = mx.array(tree)
    if mx.issubdtype(array.dtype, mx.floating):
        array = array.astype(dtype)
    return array


def _shift_right(x, offset):
    if not offset:
        return x
    padding = [(0, 0)] * x.ndim
    padding[1] = (offset, 0)
    return mx.pad(x, padding)[:, : x.shape[1]]


def _rms_unit(x, epsilon=1e-6):
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + epsilon)


def _zcrms(x, scale, dtype, epsilon=1e-6):
    xf = x.astype(mx.float32)
    rms = mx.sqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + epsilon)
    return ((1 + scale.astype(mx.float32)) * xf / rms).astype(dtype)


def _sinkhorn(logits, iterations=20):
    log_k = logits
    for _ in range(iterations):
        log_k = log_k - mx.logsumexp(log_k, axis=-1, keepdims=True)
        log_k = log_k - mx.logsumexp(log_k, axis=-2, keepdims=True)
    return mx.exp(log_k)


def _apply_rope(x, cos, sin, rotation):
    cos = mx.concatenate((cos, cos), axis=-1)
    sin = mx.concatenate((sin, sin), axis=-1)
    cos = mx.expand_dims(mx.expand_dims(cos, 0), 0)
    sin = mx.expand_dims(mx.expand_dims(sin, 0), 0)
    return (x * cos + (x @ rotation) * sin).astype(x.dtype)


def _linear(x, weight):
    if isinstance(weight, tuple):
        packed, scales, biases, group_size, bits = weight
        return mx.quantized_matmul(
            x, packed, scales, biases, transpose=True,
            group_size=group_size, bits=bits)
    return x @ weight


class MLXNeedle:
    """Needle 2 reference inference accelerated for Apple silicon."""

    def __init__(self, config, params, dtype=mx.float16, compile=True,
                 quant_bits=None, quant_group_size=64, sinkhorn_iterations=20):
        self.config = config if isinstance(config, MLXConfig) else MLXConfig.from_dict(config)
        self.dtype = dtype
        self.sinkhorn_iterations = sinkhorn_iterations
        self.params = _to_mlx(params, dtype)
        self._prepare_constants()
        self.output_weight = self.params["embedding"]["embedding"].T
        self.quant_bits = quant_bits
        if quant_bits is not None:
            self._quantize_decode_weights(quant_bits, quant_group_size)
        self._prefill_fn = self._prefill
        self._step_fn = self._step
        self._fixed_step_fn = self._fixed_step
        self._verify_fn = self._verify
        if compile:
            # Token/position gathers stay outside this graph. That leaves a
            # shape-polymorphic transformer step which can reuse one compiled
            # program while the active KV cache grows.
            self._step_fn = mx.compile(self._step, shapeless=True)
            self._fixed_step_fn = mx.compile(self._fixed_step)
            self._verify_fn = mx.compile(self._verify, shapeless=True)
        mx.eval(self.params, self.cos, self.sin)

    @classmethod
    def from_checkpoint(cls, path="checkpoints/needle2.pkl", dtype="float16",
                        compile=True, quant_bits=None, quant_group_size=64,
                        sinkhorn_iterations=20):
        if not os.path.exists(path):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                "Cactus-Compute/needle2", "checkpoints/needle2.pkl",
                repo_type="model", local_dir=".")
        with open(path, "rb") as handle:
            checkpoint = pickle.load(handle)
        if checkpoint.get("format_version") != 2:
            raise ValueError("MLX inference requires a Needle format-v2 checkpoint")
        mlx_dtype = {"float16": mx.float16, "float32": mx.float32}[dtype]
        return cls(checkpoint["config"], checkpoint["params"], mlx_dtype, compile,
                   quant_bits, quant_group_size, sinkhorn_iterations)

    @staticmethod
    def _quantize_linear(weight, bits, group_size):
        packed, scales, biases = mx.quantize(
            weight.T, group_size=group_size, bits=bits)
        return packed, scales, biases, group_size, bits

    def _quantize_decode_weights(self, bits, group_size):
        if bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError("quant_bits must be one of 2, 3, 4, 5, 6, or 8")
        for layer in self.layers:
            for name in ("qkvg", "o"):
                layer[name] = self._quantize_linear(
                    layer[name], bits, group_size)
        embedding = self.params["embedding"]["embedding"]
        packed, scales, biases = mx.quantize(
            embedding, group_size=group_size, bits=bits)
        self.output_weight = packed, scales, biases, group_size, bits
        mx.eval(self.layers, self.output_weight)

    def _prepare_constants(self):
        cfg = self.config
        head_dim = cfg.attn_dim // cfg.num_heads
        inv = 1.0 / (cfg.rope_theta ** (
            mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
        positions = mx.arange(cfg.max_seq_len, dtype=mx.float32)
        angles = positions[:, None] * inv[None, :]
        self.cos, self.sin = mx.cos(angles), mx.sin(angles)
        half = head_dim // 2
        rotation = np.zeros((head_dim, head_dim), dtype=np.float16)
        rotation[:half, half:] = np.eye(half, dtype=np.float16)
        rotation[half:, :half] = -np.eye(half, dtype=np.float16)
        self.rope_rotation = mx.array(rotation, dtype=self.dtype)

        n, layers = cfg.mhc_lanes, cfg.num_layers
        lane = mx.eye(n, dtype=mx.float32)[mx.arange(layers) % n]
        stack = self.params["stack"]
        # These small projections participate in FP32 routing on every layer.
        for name in ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res",
                     "mhc_b_pre", "mhc_b_post", "mhc_b_res",
                     "mhc_a_pre", "mhc_a_post", "mhc_a_res"):
            stack[name] = stack[name].astype(mx.float32)
        self.pre_off = 8 * lane - 4
        self.post_off = -4 * (1 - lane)
        self.layers = [self._layer_params(layer) for layer in range(layers)]
        self.hc_layers = [{
            "a_pre": stack["mhc_a_pre"][layer],
            "b_pre": stack["mhc_b_pre"][layer],
            "pre_off": self.pre_off[layer],
            "a_post": stack["mhc_a_post"][layer],
            "b_post": stack["mhc_b_post"][layer],
            "post_off": self.post_off[layer],
            "a_res": stack["mhc_a_res"][layer],
            "b_res": stack["mhc_b_res"][layer],
            "phi": mx.concatenate((
                stack["mhc_phi_pre"][layer],
                stack["mhc_phi_post"][layer],
                stack["mhc_phi_res"][layer]), axis=-1),
        } for layer in range(layers)]
        mx.eval(self.layers, self.hc_layers)

    def _engram_geometry(self):
        cfg = self.config
        orders = tuple(cfg.engram_orders)
        heads = cfg.engram_heads or max(1, cfg.d_model // (len(orders) * 128))
        return orders, heads

    def _engram_window(self):
        return ENGRAM_CONV_TAPS * max(self.config.engram_orders)

    def _engram_indices(self, tokens):
        cfg = self.config
        orders, heads = self._engram_geometry()
        u = tokens.astype(mx.uint32)
        indices = []
        for oi, order in enumerate(orders):
            for head in range(heads):
                seed = (ENGRAM_SEED * (oi * heads + head + 1)) & 0xFFFFFFFF
                acc = mx.full(u.shape, seed, dtype=mx.uint32)
                for j in range(order):
                    acc = mx.multiply(mx.bitwise_xor(acc, _shift_right(u, j)),
                                      mx.array(ENGRAM_PRIME, dtype=mx.uint32))
                acc = mx.bitwise_xor(acc, mx.right_shift(acc, 15))
                indices.append((acc % cfg.engram_slots).astype(mx.int32))
        return mx.stack(indices, axis=-1)

    def _engram_kv(self, history, valid, output_len):
        cfg = self.config
        orders, heads = self._engram_geometry()
        indices = self._engram_indices(history)
        valid_f = valid.astype(mx.float32)
        ngram_ok = mx.stack([
            _shift_right(valid_f, order - 1)
            for order in orders for _ in range(heads)
        ], axis=-1)
        tap_ok = mx.stack([
            _shift_right(valid_f, j * max(orders))
            for j in range(ENGRAM_CONV_TAPS)
        ])

        pairs = []
        for site in range(len(cfg.engram_layers)):
            ep = self.params[f"engrams_{site}"]
            tables = ep["embedding"]
            fetched = mx.stack([
                tables[i][indices[..., i]] for i in range(tables.shape[0])
            ], axis=2) * ngram_ok[..., None]
            encoded = fetched.reshape(*history.shape, -1).astype(self.dtype)
            key = encoded @ ep["key_proj"]["kernel"]
            value = encoded @ ep["value_proj"]["kernel"]
            value = sum(
                ep["taps"][j] * _shift_right(value, j * max(orders))
                * tap_ok[j][..., None]
                for j in range(ENGRAM_CONV_TAPS)
            )
            pairs.append((key[:, -output_len:], value[:, -output_len:]))
        return pairs

    def _layer_params(self, layer):
        block = self.params["stack"]["layers"]["block"]
        attention = block["self_attn"]
        return {
            "pre": block["ZCRMSNorm_0"]["scale"][layer],
            "qkvg": mx.concatenate((
                attention["q_proj"]["kernel"][layer],
                attention["k_proj"]["kernel"][layer],
                attention["v_proj"]["kernel"][layer],
                attention["gate_proj"]["kernel"][layer]), axis=-1),
            "o": attention["out_proj"]["kernel"][layer],
            "q_norm": attention["q_norm"]["scale"][layer],
            "k_norm": attention["k_norm"]["scale"][layer],
            "post": block["post_attn_norm"]["scale"][layer],
            "attn_gate": block["attn_gate"][layer],
            "pre_hada": block["pre_hada_norm"]["scale"][layer],
            "d1": block["hadamard_mlp"]["d1"][layer],
            "d2": block["hadamard_mlp"]["d2"][layer],
            "d3": block["hadamard_mlp"]["d3"][layer],
        }

    def _attention(self, x, layer, cos, sin, old_k, old_v, causal,
                   cache_position=None):
        cfg = self.config
        lp = self.layers[layer]
        batch, length, _ = x.shape
        heads, kv_heads = cfg.num_heads, cfg.num_kv_heads
        head_dim = cfg.attn_dim // heads

        projected = _linear(x, lp["qkvg"])
        q_end = cfg.attn_dim
        k_end = q_end + kv_heads * head_dim
        v_end = k_end + kv_heads * head_dim
        q = mx.take(projected, mx.arange(q_end), axis=-1).reshape(
            batch, length, heads, head_dim).transpose(0, 2, 1, 3)
        k = mx.take(projected, mx.arange(q_end, k_end), axis=-1).reshape(
            batch, length, kv_heads, head_dim).transpose(0, 2, 1, 3)
        v = mx.take(projected, mx.arange(k_end, v_end), axis=-1).reshape(
            batch, length, kv_heads, head_dim).transpose(0, 2, 1, 3)
        q = _apply_rope(_zcrms(q, lp["q_norm"], self.dtype), cos, sin,
                        self.rope_rotation)
        k = _apply_rope(_zcrms(k, lp["k_norm"], self.dtype), cos, sin,
                        self.rope_rotation)
        if cache_position is not None:
            k = mx.slice_update(old_k, k, cache_position, axes=(2,))
            v = mx.slice_update(old_v, v, cache_position, axes=(2,))
            positions = mx.arange(k.shape[2])
            mask = mx.where(positions <= cache_position, 0.0, -1e9).astype(self.dtype)
            mask = mask.reshape(1, 1, 1, -1)
        elif old_k is not None:
            old_length = old_k.shape[2]
            k = mx.concatenate((old_k, k), axis=2)
            v = mx.concatenate((old_v, v), axis=2)
            if causal:
                query_positions = mx.arange(length)[:, None] + old_length
                key_positions = mx.arange(k.shape[2])[None, :]
                mask = mx.where(
                    key_positions <= query_positions, 0.0, -1e9).astype(self.dtype)
                mask = mask.reshape(1, 1, length, k.shape[2])
            else:
                mask = None
        else:
            mask = "causal" if causal else None
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(head_dim), mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, cfg.attn_dim)
        gate = mx.take(projected, mx.arange(v_end, v_end + cfg.attn_dim), axis=-1)
        out = out * mx.sigmoid(gate)
        return _linear(out, lp["o"]), k, v

    def _hadamard(self, x, lp):
        z = mx.hadamard_transform(lp["d1"] * x)
        z = mx.hadamard_transform(lp["d2"] * z * mx.sigmoid(lp["d2"] * z))
        return lp["d3"] * z

    def _forward(self, x, caches, cos, sin, engram_kv, causal,
                 cache_position=None):
        cfg, params = self.config, self.params
        embedding = params["embedding"]["embedding"]
        batch, length, _ = x.shape
        x = mx.broadcast_to(mx.expand_dims(x, 2),
                            (batch, length, cfg.mhc_lanes, cfg.d_model))
        stack = params["stack"]
        new_caches = []

        for layer in range(cfg.num_layers):
            lp = self.layers[layer]
            hc = self.hc_layers[layer]
            nx = _rms_unit(x.reshape(batch, length, -1))
            routes = nx @ hc["phi"]
            hpre = mx.sigmoid(
                hc["a_pre"] * mx.take(
                    routes, mx.arange(cfg.mhc_lanes), axis=-1)
                + hc["b_pre"] + hc["pre_off"])
            u = mx.sum(mx.expand_dims(hpre, -1) * x.astype(mx.float32), axis=2).astype(self.dtype)
            block_x = u
            if layer in cfg.engram_layers:
                site = cfg.engram_layers.index(layer)
                ek, ev = engram_kv[site]
                alpha = mx.sigmoid(mx.sum(_rms_unit(u) * _rms_unit(ek), axis=-1)
                                   / math.sqrt(cfg.d_model))
                block_x = u + mx.expand_dims(alpha, -1).astype(self.dtype) * ev

            hidden = _zcrms(block_x, lp["pre"], self.dtype)
            old_k, old_v = (caches[layer] if caches is not None else (None, None))
            attended, key, value = self._attention(
                hidden, layer, cos, sin, old_k, old_v, causal, cache_position)
            attended = _zcrms(attended, lp["post"], self.dtype)
            y = block_x + mx.sigmoid(lp["attn_gate"]) * attended
            skip = y
            y = _zcrms(y, lp["pre_hada"], self.dtype)
            y = skip + self._hadamard(y, lp)
            delta = y - u

            hpost = 2 * mx.sigmoid(
                hc["a_post"] * mx.take(
                    routes, mx.arange(cfg.mhc_lanes, 2 * cfg.mhc_lanes), axis=-1)
                + hc["b_post"] + hc["post_off"])
            residual = mx.take(
                routes, mx.arange(2 * cfg.mhc_lanes,
                                  2 * cfg.mhc_lanes + cfg.mhc_lanes ** 2),
                axis=-1)
            hres = _sinkhorn(
                hc["a_res"]
                * residual.reshape(batch, length, cfg.mhc_lanes, cfg.mhc_lanes)
                + hc["b_res"], self.sinkhorn_iterations)
            x = (mx.einsum("btij,btjc->btic", hres, x.astype(mx.float32))
                 + mx.expand_dims(hpost, -1)
                 * mx.expand_dims(delta.astype(mx.float32), 2)).astype(self.dtype)
            new_caches.append((key, value))

        x = mx.mean(x, axis=2)
        x = _zcrms(x, stack["final_norm"]["scale"], self.dtype)
        return _linear(x, self.output_weight), new_caches

    def _prefill(self, tokens, engram_kv):
        embedding = self.params["embedding"]["embedding"]
        x = embedding[tokens] * math.sqrt(self.config.d_model)
        return self._forward(x, None, self.cos[:tokens.shape[1]],
                             self.sin[:tokens.shape[1]], engram_kv, True)

    def _step(self, x, caches, cos, sin, engram_kv):
        return self._forward(x, caches, cos, sin, engram_kv, False)

    def _fixed_step(self, x, caches, cos, sin, engram_kv, position):
        return self._forward(
            x, caches, cos, sin, engram_kv, False, position)

    def _verify(self, x, caches, cos, sin, engram_kv):
        return self._forward(x, caches, cos, sin, engram_kv, True)

    def generate(self, prompt, tokenizer, max_new_tokens=256,
                 speculative_tokens=0, fixed_cache_size=0):
        return self._generate(prompt, tokenizer, max_new_tokens=max_new_tokens,
                              speculative_tokens=speculative_tokens,
                              fixed_cache_size=fixed_cache_size)

    @staticmethod
    def _prompt_lookup(history, max_tokens, max_ngram=12):
        """Draft tokens by copying what followed an earlier matching suffix."""
        if max_tokens <= 0 or len(history) < 3:
            return []
        for size in range(min(max_ngram, len(history) // 2), 1, -1):
            suffix = history[-size:]
            for start in range(len(history) - size - 1, -1, -1):
                if history[start:start + size] != suffix:
                    continue
                follow = start + size
                available = min(max_tokens, len(history) - follow)
                if available:
                    return history[follow:follow + available]
        return []

    @staticmethod
    def _select_token(logits, constraint):
        allowed = constraint.allowed_token_ids() if constraint else None
        if allowed:
            scores = logits[mx.array(allowed, dtype=mx.int32)]
            return allowed[int(mx.argmax(scores).item())]
        return int(mx.argmax(logits).item())

    def _generate(self, prompt, tokenizer, max_new_tokens=256, constraint=None,
                  speculative_tokens=0, fixed_cache_size=0):
        prompt_ids = [BOS_ID] + tokenizer.encode(prompt)
        if len(prompt_ids) >= self.config.max_seq_len:
            raise ValueError(
                f"prompt has {len(prompt_ids)} tokens; max is {self.config.max_seq_len - 1}")
        max_new_tokens = min(max_new_tokens, self.config.max_seq_len - len(prompt_ids))

        mx.reset_peak_memory()
        tokens = mx.array([prompt_ids], dtype=mx.int32)
        valid = mx.ones(tokens.shape, dtype=mx.bool_)
        engram_kv = self._engram_kv(tokens, valid, tokens.shape[1])
        started = time.perf_counter()
        logits, caches = self._prefill_fn(tokens, engram_kv)
        mx.eval(logits, caches)
        prefill_seconds = time.perf_counter() - started

        use_fixed_cache = (
            not speculative_tokens
            and fixed_cache_size
            and len(prompt_ids) + max_new_tokens <= fixed_cache_size)
        if use_fixed_cache:
            caches = [(
                mx.pad(key, ((0, 0), (0, 0),
                             (0, fixed_cache_size - key.shape[2]), (0, 0))),
                mx.pad(value, ((0, 0), (0, 0),
                               (0, fixed_cache_size - value.shape[2]), (0, 0))))
                for key, value in caches]
            mx.eval(caches)

        generated = []
        decode_started = time.perf_counter()
        history = list(prompt_ids)
        while len(generated) < max_new_tokens:
            token = self._select_token(logits[0, -1], constraint)
            if token == EOS_ID:
                break
            if constraint:
                constraint.update(token)
            generated.append(token)
            history.append(token)
            draft = self._prompt_lookup(
                history, min(speculative_tokens, 8,
                             max_new_tokens - len(generated)))
            candidates = [token] + draft
            start_position = len(history) - 1
            context = history + draft
            window = context[-(self._engram_window() + len(candidates)):]
            window_tokens = mx.array([window], dtype=mx.int32)
            window_valid = mx.ones(window_tokens.shape, dtype=mx.bool_)
            engram_kv = self._engram_kv(
                window_tokens, window_valid, len(candidates))
            token_array = mx.array([candidates], dtype=mx.int32)
            embedding = self.params["embedding"]["embedding"]
            x = embedding[token_array] * math.sqrt(self.config.d_model)
            cos = self.cos[start_position:start_position + len(candidates)]
            sin = self.sin[start_position:start_position + len(candidates)]
            mx.eval(x, cos, sin, engram_kv)
            old_length = caches[0][0].shape[2]
            if use_fixed_cache:
                position = mx.array(start_position, dtype=mx.int32)
                next_logits, next_caches = self._fixed_step_fn(
                    x, caches, cos, sin, engram_kv, position)
            else:
                step = self._verify_fn if len(candidates) > 1 else self._step_fn
                next_logits, next_caches = step(x, caches, cos, sin, engram_kv)
            mx.eval(next_logits, next_caches)

            accepted = 1
            for index, candidate in enumerate(draft):
                predicted = self._select_token(next_logits[0, index], constraint)
                if predicted != candidate:
                    break
                if constraint:
                    constraint.update(candidate)
                generated.append(candidate)
                history.append(candidate)
                accepted += 1
            logits = next_logits[:, accepted - 1:accepted]
            if accepted == len(candidates):
                caches = next_caches
            else:
                caches = [(key[:, :, :old_length + accepted],
                           value[:, :, :old_length + accepted])
                          for key, value in next_caches]
        decode_seconds = time.perf_counter() - decode_started

        return {
            "text": tokenizer.decode(generated),
            "tokens": generated,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated),
            "prefill_tps": len(prompt_ids) / prefill_seconds if prefill_seconds else 0.0,
            "decode_tps": len(generated) / decode_seconds if decode_seconds else 0.0,
            "wall_ms": 1000 * (prefill_seconds + decode_seconds),
            "peak_ram_mb": mx.get_peak_memory() / (1024 * 1024),
        }

    def complete(self, tools, query, tokenizer, max_new_tokens=256, system="",
                 speculative_tokens=0, fixed_cache_size=0):
        tools = self._retrieve_tools(tools, query)
        tools_json = json.dumps(tools, separators=(",", ":"))
        prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        prompt = (prefix + "<|im_start|>user\n<tools>" + tools_json
                  + "</tools>\n" + query + "<|im_end|>\n<|im_start|>assistant\n")
        from .constrained import SchemaConstraint
        constraint = SchemaConstraint(tools, tokenizer)
        result = self._generate(prompt, tokenizer, max_new_tokens=max_new_tokens,
                                constraint=constraint,
                                speculative_tokens=speculative_tokens,
                                fixed_cache_size=fixed_cache_size)
        match = re.search(r"<tool_call>(.*?)</tool_call>", result["text"], re.DOTALL)
        calls, error = [], None
        if match:
            try:
                value = json.loads(match.group(1))
                calls = value if isinstance(value, list) else []
            except json.JSONDecodeError as exc:
                error = f"invalid tool-call JSON: {exc}"
        else:
            error = "model did not emit a complete <tool_call> block"
        result.update({"function_calls": calls, "error": error})
        return result

    @staticmethod
    def _retrieve_tools(tools, query, limit=5):
        if len(tools) <= limit:
            return tools
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))

        def score(tool):
            name_terms = set(tool.get("name", "").lower().split("_"))
            desc_terms = set(re.findall(r"[a-z0-9]+", tool.get("description", "").lower()))
            properties = ((tool.get("parameters") or {}).get("properties") or {})
            property_terms = set()
            for name in properties:
                property_terms.update(name.lower().split("_"))
            return (4 * len(query_terms & name_terms)
                    + 2 * len(query_terms & desc_terms)
                    + len(query_terms & property_terms))

        ranked = sorted(enumerate(tools), key=lambda item: (-score(item[1]), item[0]))
        chosen = {index for index, _ in ranked[:limit]}
        return [tool for index, tool in enumerate(tools) if index in chosen]


def load_tokenizer(path="tokenizer/tokenizer.model"):
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            "Cactus-Compute/needle2", "tokenizer/tokenizer.model",
            repo_type="model", local_dir=".")
    from .tokenizer import SANTokenizer
    return SANTokenizer(path)
