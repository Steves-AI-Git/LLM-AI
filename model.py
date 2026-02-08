"""
JARVIS-Core LLM - TransformerBlock + GPTModel forward/backward
Decoder-only Transformer with Pre-LayerNorm.
"""
import math
import random
from math_ops import zeros, add
from layers import (
    embedding_forward,
    embedding_backward,
    linear_forward,
    linear_backward,
    layernorm_forward,
    layernorm_backward,
    gelu_forward,
    gelu_backward,
)
from attention import multi_head_attention_forward, multi_head_attention_backward


def _init_weight(shape: tuple[int, ...], scale: float, rng: random.Random) -> list:
    """Xavier-like init. scale typically 0.02 for small models."""
    if len(shape) == 1:
        return [rng.gauss(0, scale) for _ in range(shape[0])]
    fan_in = shape[0] if len(shape) == 2 else shape[0] * shape[1]
    scale = scale * (1.0 / (fan_in**0.5))
    return [_init_weight(shape[1:], scale, rng) for _ in range(shape[0])]


class GPTModel:
    """
    Decoder-only Transformer.
    forward(input_ids, targets=None) -> (logits, loss or None)
    backward(dloss) accumulates grads.
    params: dict[str, Param] with value, grad.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        seed: int = 42,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        assert n_embd % n_head == 0
        self.rng = random.Random(seed)
        self.params: dict[str, list] = {}
        self.grads: dict[str, list] = {}
        self._build()

    def _build(self):
        scale = 0.02
        # Token embedding
        self.params["wte"] = _init_weight((self.vocab_size, self.n_embd), scale, self.rng)
        self.params["wpe"] = _init_weight((self.block_size, self.n_embd), scale, self.rng)
        # Blocks
        for i in range(self.n_layer):
            pfx = f"block_{i}"
            # LayerNorm before attn
            self.params[f"{pfx}_ln1_gamma"] = [1.0] * self.n_embd
            self.params[f"{pfx}_ln1_beta"] = [0.0] * self.n_embd
            # Attention: Wq, Wk, Wv, Wo
            self.params[f"{pfx}_attn_Wq"] = _init_weight((self.n_embd, self.n_embd), scale, self.rng)
            self.params[f"{pfx}_attn_Wk"] = _init_weight((self.n_embd, self.n_embd), scale, self.rng)
            self.params[f"{pfx}_attn_Wv"] = _init_weight((self.n_embd, self.n_embd), scale, self.rng)
            self.params[f"{pfx}_attn_Wo"] = _init_weight((self.n_embd, self.n_embd), scale, self.rng)
            # LayerNorm before MLP
            self.params[f"{pfx}_ln2_gamma"] = [1.0] * self.n_embd
            self.params[f"{pfx}_ln2_beta"] = [0.0] * self.n_embd
            # MLP: Linear -> GELU -> Linear (expand 4x)
            n_ffn = self.n_embd * 4
            self.params[f"{pfx}_mlp_fc1_w"] = _init_weight((self.n_embd, n_ffn), scale, self.rng)
            self.params[f"{pfx}_mlp_fc1_b"] = [0.0] * n_ffn
            self.params[f"{pfx}_mlp_fc2_w"] = _init_weight((n_ffn, self.n_embd), scale, self.rng)
            self.params[f"{pfx}_mlp_fc2_b"] = [0.0] * self.n_embd
        # Final LayerNorm
        self.params["ln_f_gamma"] = [1.0] * self.n_embd
        self.params["ln_f_beta"] = [0.0] * self.n_embd
        # Output head
        self.params["lm_head_w"] = _init_weight((self.n_embd, self.vocab_size), scale, self.rng)
        self.params["lm_head_b"] = [0.0] * self.vocab_size
        # Init grads
        for k, v in self.params.items():
            self.grads[k] = _zeros_like(v)

    def _zeros_like(self, t: list) -> list:
        if isinstance(t[0], (int, float)):
            return [0.0] * len(t)
        return [self._zeros_like(x) for x in t]

    def forward(
        self,
        input_ids: list[list[int]],
        targets: list[list[int]] | None = None,
    ) -> tuple[list, float | None]:
        """
        input_ids: (B, T)
        targets: (B, T) optional
        Returns: (logits (B,T,V), loss or None)
        """
        B, T = len(input_ids), len(input_ids[0])
        assert T <= self.block_size
        # Token + pos embeddings
        tok_emb, cache_emb = embedding_forward(self.params["wte"], input_ids)
        pos_emb = [[self.params["wpe"][t][c] for c in range(self.n_embd)] for t in range(T)]
        pos_emb_batch = [pos_emb[:] for _ in range(B)]
        x = add(tok_emb, pos_emb_batch)
        cache = {"cache_emb": cache_emb, "pos_emb_batch": pos_emb_batch}
        # Transformer blocks
        for i in range(self.n_layer):
            pfx = f"block_{i}"
            # Pre-LN + Attention + Residual
            ln1_out, ln1_cache = layernorm_forward(
                x,
                self.params[f"{pfx}_ln1_gamma"],
                self.params[f"{pfx}_ln1_beta"],
            )
            attn_out, attn_cache = multi_head_attention_forward(
                ln1_out,
                self.params[f"{pfx}_attn_Wq"],
                self.params[f"{pfx}_attn_Wk"],
                self.params[f"{pfx}_attn_Wv"],
                self.params[f"{pfx}_attn_Wo"],
                self.n_head,
                1.0 / (self.head_dim**0.5),
            )
            x = add(x, attn_out)
            # Pre-LN + MLP + Residual
            ln2_out, ln2_cache = layernorm_forward(
                x,
                self.params[f"{pfx}_ln2_gamma"],
                self.params[f"{pfx}_ln2_beta"],
            )
            fc1_out, fc1_cache = linear_forward(
                ln2_out,
                self.params[f"{pfx}_mlp_fc1_w"],
                self.params[f"{pfx}_mlp_fc1_b"],
            )
            gelu_out, gelu_cache = gelu_forward(fc1_out)
            fc2_out, fc2_cache = linear_forward(
                gelu_out,
                self.params[f"{pfx}_mlp_fc2_w"],
                self.params[f"{pfx}_mlp_fc2_b"],
            )
            x = add(x, fc2_out)
            cache[f"{pfx}_ln1_cache"] = ln1_cache
            cache[f"{pfx}_ln2_cache"] = ln2_cache
            cache[f"{pfx}_attn_cache"] = attn_cache
            cache[f"{pfx}_fc1_cache"] = fc1_cache
            cache[f"{pfx}_fc2_cache"] = fc2_cache
            cache[f"{pfx}_gelu_cache"] = gelu_cache
        cache["x_before_ln_f"] = x
        # Final LN
        x, ln_f_cache = layernorm_forward(
            x,
            self.params["ln_f_gamma"],
            self.params["ln_f_beta"],
        )
        cache["ln_f_cache"] = ln_f_cache
        # LM head
        logits, lm_head_cache = linear_forward(
            x,
            self.params["lm_head_w"],
            self.params["lm_head_b"],
        )
        cache["lm_head_cache"] = lm_head_cache
        self._cache = cache
        # Loss
        loss = None
        if targets is not None:
            from loss import cross_entropy_forward

            loss, ce_cache = cross_entropy_forward(logits, targets)
            cache["ce_cache"] = ce_cache
        return logits, loss

    def backward(self, dlogits: list | None = None):
        """
        If dlogits is None, assumes loss was computed and propagates from CE.
        Otherwise backprops from dlogits.
        """
        cache = self._cache
        if dlogits is None:
            from loss import cross_entropy_backward

            dlogits = cross_entropy_backward(0.0, cache["ce_cache"])
        # LM head backward
        dx, dw, db = linear_backward(dlogits, cache["lm_head_cache"])
        self._add_grad("lm_head_w", dw)
        self._add_grad("lm_head_b", db)
        # LN_f backward
        dx, dg, dbeta = layernorm_backward(dx, cache["ln_f_cache"])
        self._add_grad("ln_f_gamma", dg)
        self._add_grad("ln_f_beta", dbeta)
        # Blocks backward (reverse order)
        for i in range(self.n_layer - 1, -1, -1):
            pfx = f"block_{i}"
            attn_cache = cache[f"{pfx}_attn_cache"]
            # MLP backward
            d_fc2, dw2, db2 = linear_backward(dx, cache[f"{pfx}_fc2_cache"])
            self._add_grad(f"{pfx}_mlp_fc2_w", dw2)
            self._add_grad(f"{pfx}_mlp_fc2_b", db2)
            d_gelu = gelu_backward(d_fc2, cache[f"{pfx}_gelu_cache"])
            d_ln2, dw1, db1 = linear_backward(d_gelu, cache[f"{pfx}_fc1_cache"])
            self._add_grad(f"{pfx}_mlp_fc1_w", dw1)
            self._add_grad(f"{pfx}_mlp_fc1_b", db1)
            d_ln2, dg2, dbeta2 = layernorm_backward(d_ln2, cache[f"{pfx}_ln2_cache"])
            self._add_grad(f"{pfx}_ln2_gamma", dg2)
            self._add_grad(f"{pfx}_ln2_beta", dbeta2)
            dx = add(dx, d_ln2)
            # Attention backward
            d_attn, dWq, dWk, dWv, dWo = multi_head_attention_backward(dx, attn_cache)
            self._add_grad(f"{pfx}_attn_Wq", dWq)
            self._add_grad(f"{pfx}_attn_Wk", dWk)
            self._add_grad(f"{pfx}_attn_Wv", dWv)
            self._add_grad(f"{pfx}_attn_Wo", dWo)
            d_ln1, dg1, dbeta1 = layernorm_backward(d_attn, cache[f"{pfx}_ln1_cache"])
            self._add_grad(f"{pfx}_ln1_gamma", dg1)
            self._add_grad(f"{pfx}_ln1_beta", dbeta1)
            dx = add(dx, d_ln1)
        # Embedding backward (token only; pos grad goes to wpe)
        d_emb = embedding_backward(dx, cache["cache_emb"])
        self._add_grad("wte", d_emb)
        # Position embedding grad: sum over batch
        B, T, C = len(dx), len(dx[0]), len(dx[0][0])
        d_wpe = [[0.0] * C for _ in range(T)]
        for b in range(B):
            for t in range(T):
                for c in range(C):
                    d_wpe[t][c] += dx[b][t][c]
        self._add_grad("wpe", d_wpe)

    def _add_grad(self, name: str, g: list):
        self._add_to(self.grads[name], g)

    def _add_to(self, a: list, b: list):
        if isinstance(a[0], (int, float)):
            for i in range(len(a)):
                a[i] += b[i]
        else:
            for i in range(len(a)):
                self._add_to(a[i], b[i])

    def zero_grad(self):
        for k in self.grads:
            self._zero(self.grads[k])

    def _zero(self, t: list):
        if isinstance(t[0], (int, float)):
            for i in range(len(t)):
                t[i] = 0.0
        else:
            for x in t:
                self._zero(x)


def _zeros_like(t: list) -> list:
    if isinstance(t[0], (int, float)):
        return [0.0] * len(t)
    return [_zeros_like(x) for x in t]
