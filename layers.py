"""
JARVIS-Core LLM - Embedding, Linear, LayerNorm, GELU with forward/backward
"""
import math
from math_ops import (
    zeros,
    matmul,
    matmul_3d,
    transpose,
    add,
    scale,
    copy_tensor,
    transpose_3d_last_two,
    matmul_3d_batched,
)


# --- Param registry: Param has value, grad, shape ---
class Param:
    def __init__(self, value: list, name: str = ""):
        self.value = value
        self.grad = zeros(self._shape(value))
        self.name = name

    @staticmethod
    def _shape(t: list) -> tuple[int, ...]:
        s = [len(t)]
        x = t
        while x and isinstance(x[0], list):
            s.append(len(x[0]))
            x = x[0]
        return tuple(s)


# --- Embedding ---
def embedding_forward(embed_table: list, ids: list[list[int]]) -> tuple[list, dict]:
    """
    ids: (B, T) - batch of token id sequences
    embed_table: (vocab_size, n_embd)
    Returns: (B, T, n_embd)
    """
    B, T = len(ids), len(ids[0])
    vocab_size, n_embd = len(embed_table), len(embed_table[0])
    out = [[[embed_table[ids[b][t]][c] for c in range(n_embd)] for t in range(T)] for b in range(B)]
    cache = {"ids": ids, "embed_table": embed_table, "B": B, "T": T, "n_embd": n_embd}
    return out, cache


def embedding_backward(dout: list, cache: dict) -> list:
    """dout: (B, T, n_embd). Accumulates grad into embed_table."""
    ids = cache["ids"]
    B, T, n_embd = cache["B"], cache["T"], cache["n_embd"]
    vocab_size = len(cache["embed_table"])
    grad_table = [[0.0] * n_embd for _ in range(vocab_size)]
    for b in range(B):
        for t in range(T):
            idx = ids[b][t]
            for c in range(n_embd):
                grad_table[idx][c] += dout[b][t][c]
    return grad_table


# --- Linear ---
def linear_forward(x: list, w: list, bias: list) -> tuple[list, dict]:
    """
    x: (B, T, C_in), w: (C_in, C_out), bias: (C_out)
    y = x @ w + bias -> (B, T, C_out)
    """
    B, T, C_in = len(x), len(x[0]), len(x[0][0])
    C_out = len(bias)
    assert len(w) == C_in and len(w[0]) == C_out
    out = matmul_3d(x, w)  # (B, T, C_out)
    for bi in range(B):
        for t in range(T):
            for c in range(C_out):
                out[bi][t][c] += bias[c]
    cache = {"x": x, "w": w}
    return out, cache


def linear_backward(dout: list, cache: dict) -> tuple[list, list, list]:
    """dout: (B, T, C_out). Returns (dx, dw, db)."""
    x, w = cache["x"], cache["w"]
    B, T, C_in = len(x), len(x[0]), len(x[0][0])
    C_out = len(w[0])
    # dx = dout @ w^T -> (B, T, C_out) @ (C_out, C_in) -> (B, T, C_in)
    wT = transpose(w)
    dx = matmul_3d(dout, wT)
    # dw = x^T @ dout. Sum over batch and time: sum_b,t x[b,t,:]^T @ dout[b,t,:]
    dw = [[0.0] * C_out for _ in range(C_in)]
    db = [0.0] * C_out
    for bi in range(B):
        for t in range(T):
            for i in range(C_in):
                for j in range(C_out):
                    dw[i][j] += x[bi][t][i] * dout[bi][t][j]
            for j in range(C_out):
                db[j] += dout[bi][t][j]
    return dx, dw, db


# --- LayerNorm ---
def layernorm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> tuple[list, dict]:
    """
    x: (B, T, C). Normalize over last dim.
    y = (x - mean) / sqrt(var + eps) * gamma + beta
    """
    B, T, C = len(x), len(x[0]), len(x[0][0])
    out = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    mean_cache = [[0.0] * T for _ in range(B)]
    var_cache = [[0.0] * T for _ in range(B)]
    x_centered = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            mu = sum(x[b][t]) / C
            var = sum((x[b][t][c] - mu) ** 2 for c in range(C)) / C + eps
            std = math.sqrt(var)
            mean_cache[b][t] = mu
            var_cache[b][t] = var
            for c in range(C):
                x_centered[b][t][c] = (x[b][t][c] - mu) / std
                out[b][t][c] = x_centered[b][t][c] * gamma[c] + beta[c]
    cache = {"x_centered": x_centered, "gamma": gamma, "mean": mean_cache, "var": var_cache, "B": B, "T": T, "C": C}
    return out, cache


def layernorm_backward(dout: list, cache: dict) -> tuple[list, list, list]:
    """dout: (B, T, C). Returns (dx, dgamma, dbeta)."""
    x_centered = cache["x_centered"]
    gamma = cache["gamma"]
    var = cache["var"]
    B, T, C = cache["B"], cache["T"], cache["C"]
    # dbeta = sum dout
    dbeta = [0.0] * C
    dgamma = [0.0] * C
    for b in range(B):
        for t in range(T):
            for c in range(C):
                dbeta[c] += dout[b][t][c]
                dgamma[c] += x_centered[b][t][c] * dout[b][t][c]
    # dx: LayerNorm backward. y = x_norm * gamma + beta, x_norm = (x - mean) / std
    # dy/dx_norm = gamma, dx_norm/dx = 1/std * (1 - 1/C - x_norm^2 / (C * var)) ... standard LayerNorm backward
    dx = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            std = math.sqrt(var[b][t])
            x_norm = x_centered[b][t]
            # dL/dx_norm = dout * gamma
            dnorm = [dout[b][t][c] * gamma[c] for c in range(C)]
            sum_dnorm = sum(dnorm)
            sum_dnorm_xnorm = sum(dnorm[c] * x_norm[c] for c in range(C))
            for c in range(C):
                dx[b][t][c] = (dnorm[c] - sum_dnorm / C - x_norm[c] * sum_dnorm_xnorm / C) / std
    return dx, dgamma, dbeta


# --- GELU ---
def gelu_forward(x: list) -> tuple[list, dict]:
    """
    GELU(x) = x * Phi(x) where Phi is standard normal CDF.
    Approx: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    B, T, C = len(x), len(x[0]), len(x[0][0])
    out = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for c in range(C):
                v = x[b][t][c]
                out[b][t][c] = 0.5 * v * (1.0 + math.tanh(0.7978845608 * (v + 0.044715 * v * v * v)))
    cache = {"x": x, "out": copy_tensor(out)}
    return out, cache


def gelu_backward(dout: list, cache: dict) -> list:
    """
    GELU'(x) = 0.5 * (1 + tanh(...)) + 0.5 * x * (1 - tanh^2(...)) * sqrt(2/pi) * (1 + 3*0.044715*x^2)
    """
    x = cache["x"]
    B, T, C = len(x), len(x[0]), len(x[0][0])
    sqrt_2_pi = 0.7978845608
    coef = 0.044715
    dx = [[[0.0] * C for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for c in range(C):
                v = x[b][t][c]
                inner = sqrt_2_pi * (v + coef * v * v * v)
                t_inner = math.tanh(inner)
                # GELU(x) = 0.5 * x * (1 + t_inner)
                # d/dx = 0.5*(1+t_inner) + 0.5*x*(1-t_inner^2)*sqrt_2_pi*(1+3*coef*x^2)
                d_inner = 1.0 - t_inner * t_inner
                d_inner_dx = sqrt_2_pi * (1.0 + 3.0 * coef * v * v)
                gelu_prime = 0.5 * (1.0 + t_inner) + 0.5 * v * d_inner * d_inner_dx
                dx[b][t][c] = dout[b][t][c] * gelu_prime
    return dx
