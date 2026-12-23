import torch
import triton
import triton.language as tl


_SHARED_ROWS = (
    24, 32, 48, 64, 72, 96, 120, 128, 144, 160,
    168, 192, 216, 224, 256, 264, 288, 312, 320, 336,
    352, 360, 384, 528, 544, 552, 576, 600, 608, 624,
    640, 648, 672, 696, 704, 720, 736, 744, 768,
)
_ROUTER_ROWS = (
    24, 32, 48, 64, 72, 96, 120, 128, 144, 160,
    168, 192, 216, 264, 312, 352, 360, 432, 456, 512,
)


@triton.jit
def _shared_down_kernel(x, w, sx, sw, out, M: tl.constexpr):
    rows = tl.program_id(1) * 32 + tl.arange(0, 32)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((32, 64), 0, tl.int32)
    for i in range(2):
        k = i * 128 + tl.arange(0, 128)
        a = tl.load(x + (rows % M)[:, None] * 192 + k[None, :],
                    mask=k[None, :] < 192, other=0)
        b = tl.load(w + cols[None, :] * 192 + k[:, None],
                    mask=k[:, None] < 192, other=0)
        acc = tl.dot(a, b, acc)
    scale_x = tl.load(sx + rows % M)
    scale_w = tl.load(sw + cols)
    y = acc.to(tl.float32) * (scale_x[:, None] * scale_w[None, :])
    tl.store(out + rows[:, None] * 7168 + cols[None, :], y, mask=rows[:, None] < M)


def shared_down(a, w, sa, sw):
    m = a.shape[0]
    if (m not in _SHARED_ROWS or a.shape != (m, 192) or w.shape != (7168, 192)
            or sa.shape != (m, 1) or sw.shape != (7168, 1)
            or a.dtype != torch.int8 or w.dtype != torch.int8
            or sa.dtype != torch.float32 or sw.dtype != torch.float32
            or not a.is_cuda or torch.version.hip is None
            or not all(t.device == a.device and t.is_contiguous() for t in (a, w, sa, sw))
            or not torch.cuda.get_device_properties(a.device).gcnArchName.startswith("gfx938")):
        return None
    out = torch.empty((m, 7168), dtype=torch.bfloat16, device=a.device)
    _shared_down_kernel[(112, triton.cdiv(m, 32))](
        a, w, sa, sw, out, m, num_warps=4, num_stages=2
    )
    return out


@triton.jit
def _router_partial(x, w, tmp, M: tl.constexpr, BM: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    split = tl.program_id(2)
    k = split * (7168 // S) + tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(7168 // S // BK):
        a = tl.load(x + (rows % M)[:, None] * 7168 + k[None, :])
        b = tl.load(w + cols[None, :] * 7168 + k[:, None])
        acc = tl.dot(a, b, acc)
        k += BK
    tl.store(tmp + split * M * 896 + rows[:, None] * 896 + cols[None, :],
             acc, mask=rows[:, None] < M)


@triton.jit
def _router_merge(tmp, out, M: tl.constexpr, S: tl.constexpr):
    offsets = tl.program_id(0) * 128 + tl.arange(0, 128)
    partial = tl.load(tmp + tl.arange(0, S)[:, None] * M * 896 + offsets[None, :])
    tl.store(out + offsets, tl.sum(partial, axis=0))


def router(x, w):
    m = x.shape[0]
    if (m not in _ROUTER_ROWS or x.shape != (m, 7168) or w.shape != (896, 7168)
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
            or x.device != w.device or not x.is_contiguous() or not w.is_contiguous()
            or not x.is_cuda or torch.version.hip is None
            or not torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx938")):
        return None
    warps = 4
    if m <= 64:
        bm, bn, bk, s = (32 if m <= 32 else 64), 64, 128, 8
    elif m <= 128:
        bm, bn, bk, s = 64, 128, 64, 8
    elif m <= 192:
        bm, bn, bk, s = 64, 64, 128, 8
    elif m <= 256:
        bm, bn, bk, s = 128, 64, 64, 4
    else:
        bm, bn, bk, s = 128, 128, 64, 4
    tmp = torch.empty((s, m, 896), dtype=torch.float32, device=x.device)
    out = torch.empty((m, 896), dtype=torch.float32, device=x.device)
    _router_partial[(896 // bn, triton.cdiv(m, bm), s)](
        x, w, tmp, m, bm, bn, bk, s, num_warps=warps, num_stages=2
    )
    _router_merge[(m * 7,)](tmp, out, m, s, num_warps=1)
    return out
