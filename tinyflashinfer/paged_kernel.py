"""按物理页加载 K/V。每次只读取一个计算块。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged(
    Q,
    K,
    V,
    Table,
    Lengths,
    Out,
    Lse,
    sqb,
    sqh,
    sqn,
    sqd,
    n,
    columns,
    pages,
    scale,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    DECODE: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    batch = tl.program_id(2)
    group = tl.program_id(1)
    tile = tl.program_id(0)
    length = tl.load(Lengths + batch)
    rows = tl.arange(0, BM)
    dims = tl.arange(0, BD)

    if DECODE:
        # 同一个 KV 头的所有查询头共用一次 K、V 加载。不同区间并行。
        kv_head = group
        heads = group * (H // KV) + rows
        q_offset = heads * sqh
        valid_q = rows < H // KV
        span = tl.cdiv(length, SPLITS * BN) * BN
        begin = tile * span
        end = tl.minimum(begin + span, length)
        output = (batch * H + heads) * SPLITS + tile
    else:
        # 每个程序处理一个查询头的一组连续行，左边补齐的行输出零。
        kv_head = group // (H // KV)
        row = tile * BM + rows
        position = row + length - n
        q_offset = group * sqh + row * sqn
        valid_q = (row < n) & (position >= 0)
        begin = 0
        end = tl.maximum(0, tl.minimum(length, (tile + 1) * BM + length - n))
        output = (batch * n + row) * H + group

    q = tl.load(
        Q + batch * sqb + q_offset[:, None] + dims[None, :] * sqd,
        mask=valid_q[:, None] & (dims[None, :] < D),
        other=0.0,
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    for start in range(begin, end, BN):
        cols = start + tl.arange(0, BN)
        logical = cols // PAGE
        page = tl.load(
            Table + batch * columns + logical,
            mask=(cols < end) & (logical < columns),
            other=-1,
        )
        live = (page >= 0) & (page < pages)
        # 一个计算块可横跨多个不连续的物理页。用 64 位偏移访问大池。
        slots = page.to(tl.int64) * PAGE + cols % PAGE
        offsets = (slots[:, None] * KV + kv_head) * D + dims[None, :]
        load_mask = live[:, None] & (dims[None, :] < D)
        k = tl.load(K + offsets, mask=load_mask, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        keep = valid_q[:, None] & live[None, :]
        if not DECODE:
            keep = keep & (position[:, None] >= cols[None, :])
        scores = tl.where(keep, scores, -float("inf"))

        next_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp(maximum - safe_max)
        p = tl.exp(scores - safe_max[:, None])
        denom = correction * denom + tl.sum(p, 1)
        v = tl.load(V + offsets, mask=load_mask, other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc * correction[:, None])
        maximum = next_max

    norm = tl.where(denom > 0, denom, 1.0)
    if DECODE:
        write = valid_q
    else:
        write = row < n
    tl.store(
        Out + output[:, None] * D + dims[None, :],
        acc / norm[:, None],
        mask=write[:, None] & (dims[None, :] < D),
    )
    if SPLITS > 1:
        tl.store(Lse + output, maximum + tl.log(norm), mask=write)


@triton.jit
def _merge(
    Parts,
    Lse,
    Out,
    SPLITS: tl.constexpr,
    BS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """分段结果按各自的 Softmax 分母加权。空区间的 log 分母为负无穷。"""
    bh = tl.program_id(0)
    splits = tl.arange(0, BS)
    dims = tl.arange(0, BD)
    idx = bh * SPLITS + splits
    lse = tl.load(Lse + idx, mask=splits < SPLITS, other=-float("inf"))
    largest = tl.max(lse, 0)
    weights = tl.exp(lse - tl.where(largest == -float("inf"), 0.0, largest))
    total = tl.sum(weights, 0)
    parts = tl.load(
        Parts + idx[:, None] * D + dims[None, :],
        mask=(splits[:, None] < SPLITS) & (dims[None, :] < D),
        other=0.0,
    )
    result = tl.sum(weights[:, None] * parts, 0) / tl.where(total > 0, total, 1.0)
    tl.store(Out + bh * D + dims, result, mask=dims < D)


def launch(q, k, v, table, lengths, scale):
    b, h, n, d = q.shape
    pages, size, kv, _ = k.shape
    columns = table.shape[1]
    bd = max(16, triton.next_power_of_2(d))
    decode = n == 1
    splits = 1
    if decode:
        bm = max(16, triton.next_power_of_2(h // kv))
        splits = min(64, triton.cdiv(columns * size, 512))
        grid = (splits, kv, b)
    else:
        bm = 64 if d <= 128 else 32
        grid = (triton.cdiv(n, bm), h, b)
    out = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
    parts, lse = out, None
    if splits > 1:
        parts = torch.empty((b, h, splits, d), device=q.device, dtype=torch.float32)
        lse = torch.empty((b, h, splits), device=q.device, dtype=torch.float32)
    _paged[grid](
        q,
        k,
        v,
        table,
        lengths,
        parts,
        lse,
        *q.stride(),
        n,
        columns,
        pages,
        scale,
        H=h,
        KV=kv,
        D=d,
        PAGE=size,
        DECODE=decode,
        SPLITS=splits,
        BM=bm,
        BN=64,
        BD=bd,
        num_warps=4,
        num_stages=2,
    )
    if splits > 1:
        _merge[(b * h,)](parts, lse, out, splits, triton.next_power_of_2(splits), d, bd)
    return out.transpose(1, 2)
