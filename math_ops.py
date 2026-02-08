"""
JARVIS-Core LLM - Core tensor/matrix helpers using Python lists
No NumPy. All operations on nested lists.
"""
import math


def zeros(shape: tuple[int, ...]) -> list:
    """Create tensor of zeros. shape: (m, n) or (m, n, p) etc."""
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [zeros(shape[1:]) for _ in range(shape[0])]


def matmul(a: list, b: list) -> list:
    """
    Matrix multiply: (m,n) @ (n,p) -> (m,p)
    a, b are 2D lists.
    """
    m, n_a = len(a), len(a[0])
    n_b, p = len(b), len(b[0])
    assert n_a == n_b, f"matmul shape mismatch: {m}x{n_a} @ {n_b}x{p}"
    out = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            s = 0.0
            for k in range(n_a):
                s += a[i][k] * b[k][j]
            out[i][j] = s
    return out


def matmul_3d(a: list, b: list) -> list:
    """
    Batched matmul or (B,m,n) @ (B,n,p) -> (B,m,p)
    Or (B,m,n) @ (n,p) -> (B,m,p) for shared second matrix.
    For simplicity: a is (B,m,n), b is (n,p) -> (B,m,p)
    """
    B, m, n_a = len(a), len(a[0]), len(a[0][0])
    n_b, p = len(b), len(b[0])
    assert n_a == n_b, f"matmul_3d shape mismatch"
    out = [[[0.0] * p for _ in range(m)] for _ in range(B)]
    for b_idx in range(B):
        for i in range(m):
            for j in range(p):
                s = 0.0
                for k in range(n_a):
                    s += a[b_idx][i][k] * b[k][j]
                out[b_idx][i][j] = s
    return out


def matmul_3d_batched(a: list, b: list) -> list:
    """
    (B,m,n) @ (B,n,p) -> (B,m,p)
    """
    B, m, n_a = len(a), len(a[0]), len(a[0][0])
    _, n_b, p = len(b), len(b[0]), len(b[0][0])
    assert n_a == n_b, f"matmul_3d_batched shape mismatch"
    out = [[[0.0] * p for _ in range(m)] for _ in range(B)]
    for b_idx in range(B):
        for i in range(m):
            for j in range(p):
                s = 0.0
                for k in range(n_a):
                    s += a[b_idx][i][k] * b[b_idx][k][j]
                out[b_idx][i][j] = s
    return out


def transpose(a: list) -> list:
    """Transpose 2D: (m,n) -> (n,m)"""
    m, n = len(a), len(a[0])
    return [[a[i][j] for i in range(m)] for j in range(n)]


def transpose_3d_last_two(a: list) -> list:
    """Transpose last two dims: (B,m,n) -> (B,n,m)"""
    B, m, n = len(a), len(a[0]), len(a[0][0])
    return [[[a[b][i][j] for i in range(m)] for j in range(n)] for b in range(B)]


def transpose_4d_last_two(a: list) -> list:
    """Transpose last two dims: (B,H,m,n) -> (B,H,n,m)"""
    B, H, m, n = len(a), len(a[0]), len(a[0][0]), len(a[0][0][0])
    return [[[[a[b][h][i][j] for i in range(m)] for j in range(n)] for h in range(H)] for b in range(B)]


def matmul_4d_batched(a: list, b: list) -> list:
    """(B,H,m,n) @ (B,H,n,p) -> (B,H,m,p)"""
    B, H, m, n_a = len(a), len(a[0]), len(a[0][0]), len(a[0][0][0])
    _, _, n_b, p = len(b), len(b[0]), len(b[0][0]), len(b[0][0][0])
    assert n_a == n_b
    out = [[[[0.0] * p for _ in range(m)] for _ in range(H)] for _ in range(B)]
    for b_idx in range(B):
        for h in range(H):
            for i in range(m):
                for j in range(p):
                    s = 0.0
                    for k in range(n_a):
                        s += a[b_idx][h][i][k] * b[b_idx][h][k][j]
                    out[b_idx][h][i][j] = s
    return out


def add(a: list, b: list) -> list:
    """Element-wise add. Same shape."""
    if isinstance(a[0], (int, float)):
        return [a[i] + b[i] for i in range(len(a))]
    return [add(a[i], b[i]) for i in range(len(a))]


def scale(a: list, s: float) -> list:
    """Scale tensor by scalar."""
    if isinstance(a[0], (int, float)):
        return [x * s for x in a]
    return [scale(x, s) for x in a]


def copy_tensor(a: list) -> list:
    """Deep copy."""
    if isinstance(a[0], (int, float)):
        return [float(x) for x in a]
    return [copy_tensor(x) for x in a]


def reshape_2d_to_3d(a: list, B: int, m: int, n: int) -> list:
    """Reshape (B*m, n) -> (B, m, n)"""
    out = []
    for b in range(B):
        block = [a[b * m + i][:] for i in range(m)]
        out.append(block)
    return out


def reshape_3d_to_2d(a: list) -> list:
    """Reshape (B, m, n) -> (B*m, n)"""
    out = []
    for block in a:
        for row in block:
            out.append(row[:])
    return out


def log_sum_exp(x: list) -> float:
    """Log-sum-exp over 1D list for numerical stability."""
    m = max(x)
    s = 0.0
    for v in x:
        s += math.exp(v - m)
    return m + math.log(s)


def log_sum_exp_2d_over_last(x: list) -> list:
    """
    x is (m, n). Compute log-sum-exp over last dim, return (m,) of log-sum-exp values.
    """
    m, n = len(x), len(x[0])
    out = []
    for i in range(m):
        row_max = max(x[i])
        s = 0.0
        for j in range(n):
            s += math.exp(x[i][j] - row_max)
        out.append(row_max + math.log(s))
    return out


def log_sum_exp_3d_over_last(x: list) -> list:
    """
    x is (B, m, n). Compute log-sum-exp over last dim -> (B, m).
    """
    B, m, n = len(x), len(x[0]), len(x[0][0])
    out = [[0.0] * m for _ in range(B)]
    for b in range(B):
        for i in range(m):
            row_max = max(x[b][i])
            s = 0.0
            for j in range(n):
                s += math.exp(x[b][i][j] - row_max)
            out[b][i] = row_max + math.log(s)
    return out


def sum_over_last(a: list) -> list:
    """Sum over last dim. (B,m,n) -> (B,m)"""
    if isinstance(a[0][0], (int, float)):
        return [[sum(row) for row in block] for block in a]
    raise ValueError("sum_over_last: unexpected shape")


def sum_over_first(a: list) -> list:
    """Sum over first dim. (B,m,n) -> (m,n)"""
    B = len(a)
    m, n = len(a[0]), len(a[0][0])
    out = [[0.0] * n for _ in range(m)]
    for b in range(B):
        for i in range(m):
            for j in range(n):
                out[i][j] += a[b][i][j]
    return out


def shape(t: list) -> tuple[int, ...]:
    """Get tensor shape."""
    s = [len(t)]
    x = t
    while x and isinstance(x[0], list):
        s.append(len(x[0]))
        x = x[0]
    return tuple(s)
