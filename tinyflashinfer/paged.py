"""批量因果注意力，K/V 常驻 TinyVllm 的物理块池。"""

import torch


def page_table(cache):
    """从 TinyVllm 已上传的槽号取每个逻辑块的首槽。每批构建一次，各层共用。"""
    slots = cache.slots
    size = cache.pool.block_size
    width = slots.size(1)
    lengths = cache.positions[:, -1] + 1
    starts = torch.arange(0, width, size, device=slots.device)
    columns = width - lengths[:, None] + starts
    first = slots.gather(1, columns.clamp_max(width - 1))
    table = (first // size).masked_fill_(columns >= width, -1)
    return table, lengths


@torch.no_grad()
def paged_attention(q, k, v, table, lengths, *, scale=None):
    """Q 为 [B,H,N,D]，K/V 为 [页数,页大小,KV头数,D]。

    lengths 包含已写入的本轮 token。查询对应各序列的末尾 N 个位置，
    不足 N 的部分按左填充处理。table 由块池提供，未使用的尾列被忽略。
    """
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("需要四维 Q 和同形的四维 K、V 块池")
    b, heads, n, dim = q.shape
    pages, size, kv_heads, width = k.shape
    if min(b, heads, n, dim, pages, size, kv_heads) < 1:
        raise ValueError("输入维度必须为正")
    if dim != width or dim > 256 or heads % kv_heads:
        raise ValueError("头维度必须相同且不超过 256，Q 头数须为 KV 头数的整数倍")
    if (
        table.ndim != 2
        or table.size(0) != b
        or table.size(1) < 1
        or lengths.shape != (b,)
    ):
        raise ValueError("块表应为 [B,逻辑块数]，长度应为 [B]")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (table, lengths)):
        raise ValueError("块表和长度须为整数")
    if not q.is_cuda or any(t.device != q.device for t in (k, v, table, lengths)):
        raise ValueError("所有输入必须在同一 CUDA 设备")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise ValueError("Q 和 KV 池须为 BF16")
    if not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("K、V 块池必须连续，避免拷贝整个池")
    from .paged_kernel import launch

    with torch.cuda.device(q.device):
        return launch(
            q,
            k,
            v,
            table.contiguous(),
            lengths.contiguous(),
            dim**-0.5 if scale is None else scale,
        )
