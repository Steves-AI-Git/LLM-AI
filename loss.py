"""
JARVIS-Core LLM - Stable softmax + cross entropy using log-sum-exp
"""
import math
from math_ops import log_sum_exp_3d_over_last, zeros, copy_tensor


def softmax_forward(x: list) -> tuple[list, dict]:
    """
    x: (B, T, V). Softmax over last dim.
    Stable: subtract max, then exp / sum(exp).
    """
    B, T, V = len(x), len(x[0]), len(x[0][0])
    out = [[[0.0] * V for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            row = x[b][t]
            m = max(row)
            s = 0.0
            for j in range(V):
                exp_j = math.exp(row[j] - m)
                out[b][t][j] = exp_j
                s += exp_j
            for j in range(V):
                out[b][t][j] /= s
    cache = {"out": copy_tensor(out)}
    return out, cache


def softmax_backward(dout: list, cache: dict) -> list:
    """
    softmax backward: ds_i = s_i * (dL_i - sum(s_j * dL_j))
    """
    s = cache["out"]
    B, T, V = len(s), len(s[0]), len(s[0][0])
    dx = [[[0.0] * V for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            sum_sd = 0.0
            for j in range(V):
                sum_sd += s[b][t][j] * dout[b][t][j]
            for j in range(V):
                dx[b][t][j] = s[b][t][j] * (dout[b][t][j] - sum_sd)
    return dx


def cross_entropy_forward(logits: list, targets: list[list[int]]) -> tuple[float, dict]:
    """
    logits: (B, T, V). targets: (B, T) - next token ids.
    Loss = -mean over (b,t) of log_softmax(logits[b,t])[targets[b,t]]
    Uses log-sum-exp for stability: log_softmax_i = x_i - log_sum_exp(x)
    """
    B, T, V = len(logits), len(logits[0]), len(logits[0][0])
    total = 0.0
    n = 0
    log_softmax_cache = [[[0.0] * V for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            row = logits[b][t]
            lse = max(row) + math.log(sum(math.exp(row[j] - max(row)) for j in range(V)))
            for j in range(V):
                log_softmax_cache[b][t][j] = row[j] - lse
            tid = targets[b][t]
            total += -log_softmax_cache[b][t][tid]
            n += 1
    loss = total / n if n else 0.0
    cache = {"log_softmax": log_softmax_cache, "targets": targets, "B": B, "T": T, "V": V, "n": n}
    return loss, cache


def cross_entropy_backward(loss: float, cache: dict) -> list:
    """
    grad_logits: softmax - one_hot(target)
    dL/dz_i = (softmax_i - 1[i==target]) / n
    """
    log_softmax = cache["log_softmax"]
    targets = cache["targets"]
    B, T, V, n = cache["B"], cache["T"], cache["V"], cache["n"]
    # softmax = exp(log_softmax)
    scale_val = 1.0 / n
    dlogits = [[[0.0] * V for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for j in range(V):
                s_j = math.exp(log_softmax[b][t][j])
                tid = targets[b][t]
                dlogits[b][t][j] = scale_val * (s_j - (1.0 if j == tid else 0.0))
    return dlogits
