"""一个 Triton program 计算一个 batch、一个 Q 头的一组查询行。"""

import triton
import triton.language as tl


@triton.jit
def _prefill(
    Q,
    K,
    V,
    Mask,
    Out,
    sqb,
    sqh,
    sqn,
    sqd,
    skb,
    skh,
    skn,
    skd,
    svb,
    svh,
    svn,
    svd,
    N,
    scale,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // HEADS
    head = bh % HEADS
    kv_head = head // GROUP
    rows = tile * BM + tl.arange(0, BM)
    dims = tl.arange(0, BD)
    valid_q = rows < N
    if HAS_MASK:
        valid_q = valid_q & tl.load(Mask + batch * N + rows, mask=rows < N, other=False)
    q = tl.load(
        Q + batch * sqb + head * sqh + rows[:, None] * sqn + dims[None, :] * sqd,
        mask=valid_q[:, None] & (dims[None, :] < D),
        other=0.0,
    )
    k_base = K + batch * skb + kv_head * skh
    v_base = V + batch * svb + kv_head * svh
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    end = N
    if CAUSAL:
        end = tl.minimum((tile + 1) * BM, N)

    for start in range(0, end, BN):
        cols = start + tl.arange(0, BN)
        valid_k = cols < N
        if HAS_MASK:
            valid_k = valid_k & tl.load(
                Mask + batch * N + cols, mask=cols < N, other=False
            )
        valid = valid_q[:, None] & valid_k[None, :]
        if CAUSAL:
            valid = valid & (rows[:, None] >= cols[None, :])
        in_bounds = valid_k[:, None] & (dims[None, :] < D)
        k = tl.load(
            k_base + cols[:, None] * skn + dims[None, :] * skd,
            mask=in_bounds,
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(valid, scores, -float("inf"))

        # 左填充可能覆盖整个键块。空行保留 -inf 状态，计算时避免 -inf - (-inf)。
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp(maximum - safe_max)
        p = tl.exp(scores - safe_max[:, None])
        denom = denom * correction + tl.sum(p, axis=1)
        v = tl.load(
            v_base + cols[:, None] * svn + dims[None, :] * svd,
            mask=in_bounds,
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc * correction[:, None])
        maximum = next_max

    result = acc / tl.where(denom > 0, denom, 1.0)[:, None]
    tl.store(
        Out + ((batch * N + rows[:, None]) * HEADS + head) * D + dims[None, :],
        result,
        mask=(rows[:, None] < N) & (dims[None, :] < D),
    )


def launch(q, k, v, causal, mask, scale):
    import torch

    batch, heads, length, dim = q.shape
    # 直接按模型输出投影需要的顺序写回，接口返回转置视图。
    out = torch.empty((batch, length, heads, dim), device=q.device, dtype=q.dtype)
    block = 64 if dim <= 128 else 32
    grid = (triton.cdiv(length, block), batch * heads)
    _prefill[grid](
        q,
        k,
        v,
        mask.contiguous() if mask is not None else None,
        out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        length,
        scale,
        HEADS=heads,
        GROUP=heads // k.size(1),
        D=dim,
        CAUSAL=causal,
        HAS_MASK=mask is not None,
        BM=block,
        BN=block,
        BD=max(16, triton.next_power_of_2(dim)),
        num_warps=4,
        num_stages=2,
    )
    return out.transpose(1, 2)
