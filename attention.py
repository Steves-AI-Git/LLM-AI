"""
JARVIS-Core LLM - Causal multi-head self-attention with forward/backward
"""
import math
from math_ops import (
    zeros,
    matmul_3d,
    matmul_3d_batched,
    matmul_4d_batched,
    transpose,
    transpose_3d_last_two,
    transpose_4d_last_two,
    add,
    scale,
    copy_tensor,
)
from layers import linear_forward, linear_backward


def softmax_causal_forward(x: list, mask: list) -> tuple[list, dict]:
    """
    x: (B, n_head, T, T) - attention scores before softmax
    mask: (T, T) - causal mask, 0 for valid, -inf for masked
    Output: (B, n_head, T, T) softmax over last dim with mask
    """
    B, n_head, T, _ = len(x), len(x[0]), len(x[0][0]), len(x[0][0][0])
    out = [[[[0.0] * T for _ in range(T)] for _ in range(n_head)] for _ in range(B)]
    for b in range(B):
        for h in range(n_head):
            for i in range(T):
                row = [x[b][h][i][j] + mask[i][j] for j in range(T)]
                m = max(row)
                s = 0.0
                for j in range(T):
                    exp_j = math.exp(row[j] - m)
                    out[b][h][i][j] = exp_j
                    s += exp_j
                for j in range(T):
                    out[b][h][i][j] /= s
    cache = {"out": copy_tensor(out), "mask": mask}
    return out, cache


def softmax_causal_backward(dout: list, cache: dict) -> list:
    """Backward through masked softmax."""
    s = cache["out"]
    B, n_head, T, _ = len(s), len(s[0]), len(s[0][0]), len(s[0][0][0])
    dx = [[[[0.0] * T for _ in range(T)] for _ in range(n_head)] for _ in range(B)]
    for b in range(B):
        for h in range(n_head):
            for i in range(T):
                sum_sd = 0.0
                for j in range(T):
                    sum_sd += s[b][h][i][j] * dout[b][h][i][j]
                for j in range(T):
                    dx[b][h][i][j] = s[b][h][i][j] * (dout[b][h][i][j] - sum_sd)
    return dx


def multi_head_attention_forward(
    x: list,
    Wq: list,
    Wk: list,
    Wv: list,
    Wo: list,
    n_head: int,
    scale_factor: float,
) -> tuple[list, dict]:
    """
    x: (B, T, C). C = n_head * head_dim.
    Q = x @ Wq, K = x @ Wk, V = x @ Wv
    Reshape to (B, n_head, T, head_dim)
    attn = softmax(Q @ K^T / sqrt(d_k)) with causal mask
    out = attn @ V -> (B, n_head, T, head_dim) -> concat -> (B, T, C)
    out = out @ Wo
    """
    B, T, C = len(x), len(x[0]), len(x[0][0])
    head_dim = C // n_head
    assert C == n_head * head_dim
    # Linear projections
    Q, cache_q = linear_forward(x, Wq, [0.0] * C)
    K, cache_k = linear_forward(x, Wk, [0.0] * C)
    V, cache_v = linear_forward(x, Wv, [0.0] * C)
    # Reshape: (B,T,C) -> (B,T,n_head,head_dim) -> (B,n_head,T,head_dim)
    Q_heads = _reshape_for_heads(Q, B, T, n_head, head_dim)
    K_heads = _reshape_for_heads(K, B, T, n_head, head_dim)
    V_heads = _reshape_for_heads(V, B, T, n_head, head_dim)
    # Q @ K^T: (B,n_head,T,head_dim) @ (B,n_head,head_dim,T) -> (B,n_head,T,T)
    K_T = transpose_4d_last_two(K_heads)
    scores = matmul_4d_batched(Q_heads, K_T)
    scores = scale(scores, scale_factor)
    # Causal mask
    mask = _causal_mask(T)
    attn, cache_attn = softmax_causal_forward(scores, mask)
    # attn @ V: (B,n_head,T,T) @ (B,n_head,T,head_dim) -> (B,n_head,T,head_dim)
    attn_V = matmul_4d_batched(attn, V_heads)
    # Reshape back: (B,n_head,T,head_dim) -> (B,T,C)
    out_concat = _reshape_from_heads(attn_V, B, T, n_head, head_dim)
    out, cache_o = linear_forward(out_concat, Wo, [0.0] * C)
    cache = {
        "cache_q": cache_q,
        "cache_k": cache_k,
        "cache_v": cache_v,
        "cache_attn": cache_attn,
        "cache_o": cache_o,
        "Q": Q,
        "K": K,
        "V": V,
        "Q_heads": Q_heads,
        "K_heads": K_heads,
        "V_heads": V_heads,
        "attn": attn,
        "out_concat": out_concat,
        "x": x,
        "Wq": Wq,
        "Wk": Wk,
        "Wv": Wv,
        "Wo": Wo,
        "B": B,
        "T": T,
        "C": C,
        "n_head": n_head,
        "head_dim": head_dim,
    }
    return out, cache


def _reshape_for_heads(x: list, B: int, T: int, n_head: int, head_dim: int) -> list:
    """(B,T,C) -> (B,n_head,T,head_dim)"""
    out = [[[[0.0] * head_dim for _ in range(T)] for _ in range(n_head)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for h in range(n_head):
                for d in range(head_dim):
                    out[b][h][t][d] = x[b][t][h * head_dim + d]
    return out


def _reshape_from_heads(x: list, B: int, T: int, n_head: int, head_dim: int) -> list:
    """(B,n_head,T,head_dim) -> (B,T,C)"""
    C = n_head * head_dim
    out = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for h in range(n_head):
                for d in range(head_dim):
                    out[b][t][h * head_dim + d] = x[b][h][t][d]
    return out


def _causal_mask(T: int) -> list:
    """(T,T) mask: 0 for j<=i, -inf for j>i"""
    mask = [[0.0] * T for _ in range(T)]
    for i in range(T):
        for j in range(i + 1, T):
            mask[i][j] = -1e9
    return mask


def multi_head_attention_backward(dout: list, cache: dict) -> tuple[list, list, list, list, list]:
    """Returns (dx, dWq, dWk, dWv, dWo)."""
    cache_o = cache["cache_o"]
    cache_attn = cache["cache_attn"]
    Q_heads = cache["Q_heads"]
    K_heads = cache["K_heads"]
    V_heads = cache["V_heads"]
    out_concat = cache["out_concat"]
    cache_q, cache_k, cache_v = cache["cache_q"], cache["cache_k"], cache["cache_v"]
    Wq, Wk, Wv, Wo = cache["Wq"], cache["Wk"], cache["Wv"], cache["Wo"]
    B, T, C = cache["B"], cache["T"], cache["C"]
    n_head, head_dim = cache["n_head"], cache["head_dim"]
    # Backward through output projection
    dout_concat, dWo, _ = linear_backward(dout, cache_o)
    # Reshape dout_concat: (B,T,C) -> (B,n_head,T,head_dim)
    d_attn_V = _reshape_for_heads(dout_concat, B, T, n_head, head_dim)
    # d(attn @ V): dattn = d_attn_V @ V^T, dV = attn^T @ d_attn_V
    attn = cache["attn"]
    attn_T = transpose_4d_last_two(attn)
    V_heads_T = transpose_4d_last_two(V_heads)
    d_attn = matmul_4d_batched(d_attn_V, V_heads_T)
    d_V_heads = matmul_4d_batched(attn_T, d_attn_V)
    d_attn = softmax_causal_backward(d_attn, cache_attn)
    d_scores = scale(d_attn, 1.0 / (head_dim**0.5))
    # scores = Q @ K^T. dscores known.
    # dQ = dscores @ K (scores: T,T, K: T,head_dim -> dQ: T,head_dim)
    # dK = dscores^T @ Q (scores^T: T,T, Q: T,head_dim -> dK: T,head_dim)
    d_Q_heads = matmul_4d_batched(d_scores, K_heads)
    d_scores_T = transpose_4d_last_two(d_scores)
    d_K_heads = matmul_4d_batched(d_scores_T, Q_heads)
    # Reshape d_Q_heads, d_K_heads, d_V_heads -> (B,T,C)
    dQ = _reshape_from_heads(d_Q_heads, B, T, n_head, head_dim)
    dK = _reshape_from_heads(d_K_heads, B, T, n_head, head_dim)
    dV = _reshape_from_heads(d_V_heads, B, T, n_head, head_dim)
    # Linear backward for Q,K,V
    dx_q, dWq, _ = linear_backward(dQ, cache_q)
    dx_k, dWk, _ = linear_backward(dK, cache_k)
    dx_v, dWv, _ = linear_backward(dV, cache_v)
    dx = add(add(dx_q, dx_k), dx_v)
    return dx, dWq, dWk, dWv, dWo
