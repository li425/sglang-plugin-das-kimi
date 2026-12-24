import torch
import triton
import triton.language as tl


@triton.jit
def _norm_gate(X, G, W, Y, eps, stride_g: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.arange(0, 128)
    idx = rows[:, None] * 128 + h[None, :]
    x = tl.load(X + idx).to(tl.float32)
    g = tl.load(G + (rows[:, None] // 12) * stride_g + (rows[:, None] % 12) * 128 + h[None, :]).to(tl.float32)
    w = tl.load(W + h).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x*x, 1) / 128.0 + eps)
    y = x * inv[:, None] * w[None, :] * tl.sigmoid(g)
    tl.store(Y + idx, y)


def gate(x, g, w, eps):
    block = warps = 4
    out = x
    _norm_gate[(x.numel() // (128 * block),)](x, g, w, out, eps, g.stride(-3), block, num_warps=warps)
    return out
