"""
JARVIS-Core LLM - AdamW + gradient clipping
"""
import math
from math_ops import zeros, copy_tensor, add, scale


def clip_grad_norm(grads: dict[str, list], max_norm: float) -> float:
    """Global gradient norm clipping. Returns total norm before clip."""
    total_sq = 0.0
    for g in grads.values():
        total_sq += _sum_sq(g)
    total_norm = math.sqrt(total_sq)
    if total_norm <= max_norm or max_norm <= 0:
        return total_norm
    scale_factor = max_norm / total_norm
    for g in grads.values():
        _scale_inplace(g, scale_factor)
    return total_norm


def _sum_sq(t: list) -> float:
    if isinstance(t[0], (int, float)):
        return sum(x * x for x in t)
    return sum(_sum_sq(x) for x in t)


def _scale_inplace(t: list, s: float):
    if isinstance(t[0], (int, float)):
        for i in range(len(t)):
            t[i] *= s
    else:
        for x in t:
            _scale_inplace(x, s)


class AdamW:
    """
    AdamW from scratch.
    Weight decay applied to weights only (exclude LayerNorm scale/bias and biases).
    """

    def __init__(
        self,
        params: dict[str, list],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        no_decay_keys: tuple[str, ...] = ("gamma", "beta", "bias"),
    ):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.no_decay_keys = no_decay_keys
        self.t = 0
        self.m: dict[str, list] = {}
        self.v: dict[str, list] = {}
        for k, p in params.items():
            self.m[k] = _zeros_like(p)
            self.v[k] = _zeros_like(p)

    def step(self, grads: dict[str, list]):
        self.t += 1
        for k in self.params:
            if k not in grads:
                continue
            g = grads[k]
            p = self.params[k]
            skip_wd = any(nd in k for nd in self.no_decay_keys)
            # m = beta1 * m + (1 - beta1) * g
            _adam_update_m(self.m[k], g, self.beta1)
            # v = beta2 * v + (1 - beta2) * g^2
            _adam_update_v(self.v[k], g, self.beta2)
            # Bias correction
            m_hat = _scale_copy(self.m[k], 1.0 / (1.0 - self.beta1**self.t))
            v_hat = _scale_copy(self.v[k], 1.0 / (1.0 - self.beta2**self.t))
            # Weight decay first (decoupled): p *= (1 - lr*wd)
            if not skip_wd and self.weight_decay != 0:
                _scale_inplace(p, 1.0 - self.lr * self.weight_decay)
            # p -= lr * (m_hat / (sqrt(v_hat) + eps))
            _adam_apply(p, m_hat, v_hat, self.lr, self.eps)

    def zero_grad(self, grads: dict[str, list]):
        for g in grads.values():
            _zero_inplace(g)


def _zeros_like(t: list) -> list:
    if isinstance(t[0], (int, float)):
        return [0.0] * len(t)
    return [_zeros_like(x) for x in t]


def _zero_inplace(t: list):
    if isinstance(t[0], (int, float)):
        for i in range(len(t)):
            t[i] = 0.0
    else:
        for x in t:
            _zero_inplace(x)


def _adam_update_m(m: list, g: list, beta: float):
    if isinstance(m[0], (int, float)):
        for i in range(len(m)):
            m[i] = beta * m[i] + (1.0 - beta) * g[i]
    else:
        for i in range(len(m)):
            _adam_update_m(m[i], g[i], beta)


def _adam_update_v(v: list, g: list, beta: float):
    if isinstance(v[0], (int, float)):
        for i in range(len(v)):
            v[i] = beta * v[i] + (1.0 - beta) * g[i] * g[i]
    else:
        for i in range(len(v)):
            _adam_update_v(v[i], g[i], beta)


def _scale_copy(t: list, s: float) -> list:
    if isinstance(t[0], (int, float)):
        return [x * s for x in t]
    return [_scale_copy(x, s) for x in t]


def _adam_apply(p: list, m: list, v: list, lr: float, eps: float):
    if isinstance(p[0], (int, float)):
        for i in range(len(p)):
            p[i] -= lr * m[i] / (math.sqrt(v[i]) + eps)
    else:
        for i in range(len(p)):
            _adam_apply(p[i], m[i], v[i], lr, eps)


def _scale_inplace(t: list, s: float):
    if isinstance(t[0], (int, float)):
        for i in range(len(t)):
            t[i] *= s
    else:
        for x in t:
            _scale_inplace(x, s)
