"""RMSNorm 及可选融合 Q/K 归一化的半维旋转。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(x, weight, eps, D: tl.constexpr):
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    # 保留原模型归一化、乘权重两个 BF16 舍入点。
    scaled = (x * inv).to(tl.bfloat16)
    return (scaled * weight).to(tl.bfloat16)


@triton.jit
def _norm(X, W, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0).to(tl.int64) * D + col
    x = tl.load(X + idx, col < D, 0.0).to(tl.float32)
    w = tl.load(W + col, col < D, 0.0)
    tl.store(Y + idx, _rms(x, w, eps, D), col < D)


@triton.jit
def _rope(
    Q,
    K,
    Cos,
    Sin,
    QW,
    KW,
    Qout,
    Kout,
    eps,
    tokens,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSED: tl.constexpr,
    SHARED: tl.constexpr,
):
    # 每个程序计算一个 token 的一个头，Q 和 K 共用一次启动。
    row = tl.program_id(0)
    head = row % (HQ + HK)
    token = (row // (HQ + HK)).to(tl.int64)
    if head < HQ:
        offset = (token * HQ + head) * D
        src = Q + offset
        dst = Qout + offset
    else:
        offset = (token * HK + head - HQ) * D
        src = K + offset
        dst = Kout + offset

    col = tl.arange(0, BLOCK)
    valid = col < D
    x = tl.load(src + col, valid, 0.0)
    if FUSED:
        if head < HQ:
            weight = tl.load(QW + col, valid, 0.0)
        else:
            weight = tl.load(KW + col, valid, 0.0)
        x = _rms(x.to(tl.float32), weight, eps, D)

    pos = (token % tokens if SHARED else token) * D + col
    c = tl.load(Cos + pos, valid, 0.0)
    s = tl.load(Sin + pos, valid, 0.0)
    # 取同一向量另一半。补齐列只访问第 0 项，最终不写回。
    half = D // 2
    other = tl.where(valid, (col + half) % D, 0)
    paired = tl.gather(x, other, axis=0)
    rotated = tl.where(col < half, -paired, paired)
    result = (x * c).to(tl.bfloat16) + (rotated * s).to(tl.bfloat16)
    tl.store(dst + col, result, valid)


def launch_norm(x, weight, eps):
    out = torch.empty_like(x)
    d = x.size(-1)
    _norm[(x.numel() // d,)](
        x,
        weight,
        out,
        eps,
        d,
        triton.next_power_of_2(d),
        num_warps=1 if d <= 256 else 4,
    )
    return out


def launch_rope(q, k, cos, sin, qw, kw, eps):
    b, n, hq, d = q.shape
    hk = k.size(2)
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    _rope[(b * n * (hq + hk),)](
        q,
        k,
        cos,
        sin,
        qw,
        kw,
        qo,
        ko,
        eps,
        n,
        hq,
        hk,
        d,
        triton.next_power_of_2(d),
        qw is not None,
        cos.size(0) == 1,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return qo, ko
