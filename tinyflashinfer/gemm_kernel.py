"""分块矩阵乘法与共享输入的分组投影。"""

import triton
import triton.language as tl


@triton.jit
def _tile(
    X,
    W,
    Bias,
    Y,
    pid,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    if BM == 1:
        # 单 token Decode。按输出通道分工，每个通道对 K 做一次点积。
        cols = pid * BN + tl.arange(0, BN)
        lanes = tl.arange(0, BK)
        acc = tl.full((BN, BK), 0, tl.float32)
        for start in range(0, K, BK):
            k = start + lanes
            x = tl.load(X + k, k < K, 0.0)
            w = tl.load(
                W + cols[:, None].to(tl.int64) * K + k[None, :],
                (cols[:, None] < N) & (k[None, :] < K),
                0.0,
            )
            acc += w.to(tl.float32) * x[None, :].to(tl.float32)
        y = tl.sum(acc, axis=1)
        if Bias is not None:
            y += tl.load(Bias + cols, cols < N, 0.0).to(tl.float32)
        tl.store(Y + cols, y, cols < N)
    else:
        # 每组相邻程序处理最多 8 个行块，优先复用同一权重块。
        ntiles = tl.cdiv(N, BN)
        first = (pid // (8 * ntiles)) * 8
        count = tl.minimum(tl.cdiv(M, BM) - first, 8)
        local = pid % (8 * ntiles)
        rows = (first + local % count) * BM + tl.arange(0, BM)
        cols = (local // count) * BN + tl.arange(0, BN)
        lanes = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for start in range(0, K, BK):
            k = start + lanes
            x = tl.load(
                X + rows[:, None].to(tl.int64) * K + k[None, :],
                (rows[:, None] < M) & (k[None, :] < K),
                0.0,
            )
            w = tl.load(
                W + cols[:, None].to(tl.int64) * K + k[None, :],
                (cols[:, None] < N) & (k[None, :] < K),
                0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        if Bias is not None:
            acc += tl.load(Bias + cols, cols < N, 0.0)[None, :].to(tl.float32)
        tl.store(
            Y + rows[:, None].to(tl.int64) * N + cols[None, :],
            acc,
            (rows[:, None] < M) & (cols[None, :] < N),
        )


@triton.jit
def _grouped(
    X,
    Weights,
    Biases,
    Outputs,
    M,
    K: tl.constexpr,
    WIDTHS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # 按各投影实际需要的输出块数划分程序编号。无需拼接权重或拆分结果。
    pid = tl.program_id(0)
    base = 0
    for i in tl.static_range(len(WIDTHS)):
        size = tl.cdiv(M, BM) * tl.cdiv(WIDTHS[i], BN)
        if (pid >= base) & (pid < base + size):
            _tile(
                X,
                Weights[i],
                Biases[i],
                Outputs[i],
                pid - base,
                M,
                WIDTHS[i],
                K,
                BM,
                BN,
                BK,
            )
        base += size


def launch(x, weights, biases, widths):
    k = x.size(-1)
    m = x.numel() // k
    outputs = tuple(x.new_empty((*x.shape[:-1], n)) for n in widths)
    if m == 1:
        bm, bn, bk = 1, 4, 256
    elif m < 64:
        bm, bn, bk = max(16, triton.next_power_of_2(m)), 64, 32
    else:
        bm, bn, bk = 128, 128, 32
    blocks = triton.cdiv(m, bm) * sum(triton.cdiv(n, bn) for n in widths)
    _grouped[(blocks,)](
        x,
        weights,
        biases,
        outputs,
        m,
        k,
        widths,
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=3,
    )
    return outputs
