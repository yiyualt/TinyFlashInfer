"""整段 Prefill 自注意力。Q、K、V 按 [batch, heads, tokens, dim] 排列。"""

import torch


def _validate(q, k, v, mask):
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Q、K、V 必须为四维，K 和 V 的形状必须相同")
    batch, heads, length, dim = q.shape
    if min(*q.shape, k.size(1)) <= 0 or heads % k.size(1):
        raise ValueError("各维度须为正且 Q 头数必须能被 KV 头数整除")
    if k.shape[0] != batch or k.shape[2:] != (length, dim):
        raise ValueError("Prefill 的 Q、K、V 必须具有相同批量、序列长度和头维度")
    if not q.is_floating_point() or any(
        x.device != q.device or x.dtype != q.dtype for x in (k, v)
    ):
        raise ValueError("Q、K、V 必须在同一设备上，且浮点类型相同")
    if mask is not None and (
        mask.device != q.device
        or mask.dtype != torch.bool
        or mask.shape != (batch, length)
    ):
        raise ValueError("mask 应为同设备的 [batch, tokens] 布尔张量")


@torch.no_grad()
def naive_attention(q, k, v, *, causal=True, mask=None, scale=None):
    """显式创建完整的注意力矩阵，Softmax 使用 FP32。"""
    _validate(q, k, v, mask)
    _, heads, length, dim = q.shape
    groups = heads // k.size(1)
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    scores = q @ k.transpose(-2, -1)
    scores.mul_(dim**-0.5 if scale is None else scale)
    if causal:
        future = torch.ones(length, length, device=q.device, dtype=torch.bool)
        future.triu_(1)
        scores.masked_fill_(future, -torch.inf)
    if mask is not None:
        scores.masked_fill_(~mask[:, None, None, :], -torch.inf)
        # 填充行没有有效输出。先避免全负无穷做 softmax，再清零输出。
        scores.masked_fill_(~mask[:, None, :, None], 0)
    p = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
    out = p @ v
    if mask is not None:
        out.masked_fill_(~mask[:, None, :, None], 0)
    return out


@torch.no_grad()
def flash_attention(q, k, v, *, causal=True, mask=None, scale=None):
    """只运行自研 Triton 前向，不支持的输入直接报错。"""
    _validate(q, k, v, mask)
    if not q.is_cuda or q.dtype != torch.bfloat16:
        raise ValueError("TinyFlashAttention 需要 CUDA BF16 输入")
    if q.size(-1) > 256:
        raise ValueError("头维度最大为 256")
    from .kernel import launch

    with torch.cuda.device(q.device):
        return launch(
            q, k, v, causal, mask, q.size(-1) ** -0.5 if scale is None else scale
        )
