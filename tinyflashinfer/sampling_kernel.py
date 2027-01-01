"""已按分数降序排列。直接在未归一化的累计权重上截断、采样。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _cdf(Scores, start, maximum, temp, N: tl.constexpr, BLOCK: tl.constexpr):
    col = start + tl.arange(0, BLOCK)
    x = tl.load(Scores + col, col < N, -float("inf")).to(tl.float32)
    return tl.cumsum(tl.exp((x - maximum) / temp), axis=0)


@triton.jit
def _sample(Scores, Ids, U, Out, temp, p, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    maximum = tl.load(Scores + base).to(tl.float32)
    cdf = _cdf(Scores + base, 0, maximum, temp, N, BLOCK)
    cutoff = tl.max(cdf, 0) * p
    # 取第一个达到阈值的位置对应的累计权重，包括跨过阈值的 token。
    mass = tl.min(tl.where(cdf >= cutoff, cdf, float("inf")), 0)
    target = tl.load(U + row) * mass
    rank = tl.sum((cdf <= target).to(tl.int32), 0)
    tl.store(Out + row, tl.load(Ids + base + tl.minimum(rank, N - 1)))


@triton.jit
def _block_mass(Scores, Mass, temp, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    base = row.to(tl.int64) * N
    maximum = tl.load(Scores + base).to(tl.float32)
    cdf = _cdf(Scores + base, block * BLOCK, maximum, temp, N, BLOCK)
    tl.store(Mass + row * tl.num_programs(1) + block, tl.max(cdf, 0))


@triton.jit
def _locate(
    prefix, target, RIGHT: tl.constexpr, COUNT: tl.constexpr, WIDTH: tl.constexpr
):
    # Top-P 取第一个 >= 的块，抽样取第一个 > 的块。
    before = prefix <= target if RIGHT else prefix < target
    block = tl.minimum(tl.sum(before.to(tl.int32), 0), COUNT - 1)
    offset = tl.max(tl.where(tl.arange(0, WIDTH) < block, prefix, 0.0), 0)
    return block, offset


@triton.jit
def _sample_large(
    Scores,
    Ids,
    Mass,
    U,
    Out,
    temp,
    p,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    maximum = tl.load(Scores + base).to(tl.float32)
    i = tl.arange(0, WIDTH)
    prefix = tl.cumsum(tl.load(Mass + row * COUNT + i, i < COUNT, 0.0), 0)
    total = tl.max(prefix, 0)
    cutoff = total * p

    # 大词表仅重读截断点和采样点所在的两个块。
    block, offset = _locate(prefix, cutoff, False, COUNT, WIDTH)
    cdf = offset + _cdf(Scores + base, block * BLOCK, maximum, temp, N, BLOCK)
    mass = tl.min(tl.where(cdf >= cutoff, cdf, float("inf")), 0)
    mass = tl.minimum(mass, tl.max(cdf, 0))
    target = tl.load(U + row) * tl.minimum(mass, total)
    chosen, prev = _locate(prefix, target, True, COUNT, WIDTH)
    local = _cdf(Scores + base, chosen * BLOCK, maximum, temp, N, BLOCK)
    rank = tl.sum((local <= target - prev).to(tl.int32), 0)
    idx = chosen * BLOCK + tl.minimum(rank, BLOCK - 1)
    tl.store(Out + row, tl.load(Ids + base + tl.minimum(idx, N - 1)))


def launch(scores, ids, u, temperature, top_p):
    batch, n = scores.shape
    out = torch.empty_like(u, dtype=torch.long)
    if n <= 4096:
        _sample[(batch,)](
            scores, ids, u, out, temperature, top_p, n, triton.next_power_of_2(n)
        )
    else:
        block = 1024
        count = triton.cdiv(n, block)
        masses = scores.new_empty((batch, count), dtype=torch.float32)
        _block_mass[(batch, count)](scores, masses, temperature, n, block)
        _sample_large[(batch,)](
            scores,
            ids,
            masses,
            u,
            out,
            temperature,
            top_p,
            n,
            block,
            count,
            triton.next_power_of_2(count),
        )
    return out
