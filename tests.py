"""
JARVIS-Core LLM - Sanity checks + small gradient check
"""
import math
import random
import sys
import os

# Ensure we can import from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from math_ops import matmul, transpose, zeros, matmul_3d, matmul_3d_batched, matmul_4d_batched
from layers import linear_forward, linear_backward, layernorm_forward, layernorm_backward
from loss import cross_entropy_forward, cross_entropy_backward
from model import GPTModel


def test_matmul_shape():
    """Test matmul output shape."""
    a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    b = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    c = matmul(a, b)
    assert len(c) == 3 and len(c[0]) == 3
    print("matmul shape OK")


def test_linear_forward_backward():
    """Test linear layer forward/backward shape."""
    B, T, C_in, C_out = 2, 4, 8, 16
    x = [[[float(i + j + k) for k in range(C_in)] for j in range(T)] for i in range(B)]
    w = [[0.01 * (i - j) for j in range(C_out)] for i in range(C_in)]
    b = [0.0] * C_out
    out, cache = linear_forward(x, w, b)
    assert len(out) == B and len(out[0]) == T and len(out[0][0]) == C_out
    dout = [[[1.0] * C_out for _ in range(T)] for _ in range(B)]
    dx, dw, db = linear_backward(dout, cache)
    assert len(dx) == B and len(dx[0]) == T and len(dx[0][0]) == C_in
    assert len(dw) == C_in and len(dw[0]) == C_out
    assert len(db) == C_out
    print("linear forward/backward shape OK")


def test_cross_entropy():
    """Test cross entropy forward/backward."""
    B, T, V = 2, 4, 10
    logits = [[[float(j) for j in range(V)] for _ in range(T)] for _ in range(B)]
    targets = [[i % V for i in range(T)] for _ in range(B)]
    loss, cache = cross_entropy_forward(logits, targets)
    assert isinstance(loss, float) and loss > 0
    dlogits = cross_entropy_backward(loss, cache)
    assert len(dlogits) == B and len(dlogits[0]) == T and len(dlogits[0][0]) == V
    print("cross entropy OK")


def test_gradient_check_linear():
    """Numerical gradient check for linear layer."""
    eps = 1e-5
    B, T, C_in, C_out = 1, 2, 4, 4
    x = [[[0.1 * (i + j + k) for k in range(C_in)] for j in range(T)] for i in range(B)]
    w = [[0.01 for _ in range(C_out)] for _ in range(C_in)]
    b = [0.0] * C_out
    out, cache = linear_forward(x, w, b)
    dout = [[[1.0] * C_out for _ in range(T)] for _ in range(B)]
    dx, dw, db = linear_backward(dout, cache)
    # Numerical grad for w[0][0]
    w_plus = [row[:] for row in w]
    w_plus[0][0] += eps
    out_plus, _ = linear_forward(x, w_plus, b)
    loss_plus = sum(out_plus[b][t][c] for b in range(B) for t in range(T) for c in range(C_out))
    w_minus = [row[:] for row in w]
    w_minus[0][0] -= eps
    out_minus, _ = linear_forward(x, w_minus, b)
    loss_minus = sum(out_minus[b][t][c] for b in range(B) for t in range(T) for c in range(C_out))
    num_grad = (loss_plus - loss_minus) / (2 * eps)
    assert abs(dw[0][0] - num_grad) < 1e-3
    print("linear gradient check OK")


def test_model_forward():
    """Test model forward shape."""
    vocab_size = 32
    block_size = 16
    n_layer, n_head, n_embd = 2, 2, 64
    model = GPTModel(vocab_size, block_size, n_layer, n_head, n_embd, seed=42)
    B, T = 2, 8
    input_ids = [[i % vocab_size for i in range(T)] for _ in range(B)]
    targets = [[(i + 1) % vocab_size for i in range(T)] for _ in range(B)]
    logits, loss = model.forward(input_ids, targets)
    assert len(logits) == B and len(logits[0]) == T and len(logits[0][0]) == vocab_size
    assert loss is not None and loss > 0
    print("model forward OK")


def test_overfit():
    """Tiny overfit: loss should drop on repeated same batch."""
    random.seed(42)
    vocab_size = 16
    block_size = 8
    n_layer, n_head, n_embd = 1, 2, 32
    model = GPTModel(vocab_size, block_size, n_layer, n_head, n_embd, seed=42)
    from optim import AdamW, clip_grad_norm
    optimizer = AdamW(model.params, lr=1e-3, weight_decay=0.0)
    # Same batch every time
    input_ids = [[i % vocab_size for i in range(block_size)] for _ in range(4)]
    targets = [[(i + 1) % vocab_size for i in range(block_size)] for _ in range(4)]
    losses = []
    for step in range(100):
        logits, loss = model.forward(input_ids, targets)
        losses.append(loss)
        model.backward()
        clip_grad_norm(model.grads, 5.0)
        optimizer.step(model.grads)
        model.zero_grad()
    assert losses[-1] < losses[0]
    print(f"overfit: loss {losses[0]:.4f} -> {losses[-1]:.4f} OK")


def main():
    test_matmul_shape()
    test_linear_forward_backward()
    test_cross_entropy()
    test_gradient_check_linear()
    test_model_forward()
    test_overfit()
    print("All tests passed.")


if __name__ == "__main__":
    main()
