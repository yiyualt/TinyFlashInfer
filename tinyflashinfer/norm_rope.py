"""Qwen 推理前向。Q、K 直接使用投影后的 [batch, tokens, heads, dim]。"""

import math

import torch


def _check(x, *others):
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("需要 CUDA BF16 输入")
    for tensor in (x, *others):
        if tensor.device != x.device or tensor.dtype != x.dtype:
            raise ValueError("所有输入须在同一设备上，且类型相同")
        if not tensor.is_contiguous():
            raise ValueError("输入必须连续")


def _check_norm(weight, dim, eps):
    if weight.shape != (dim,):
        raise ValueError("RMSNorm 权重长度必须等于输入的最后一维")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps 必须是有限正数")


@torch.no_grad()
def rms_norm(x, weight, eps=1e-6):
    """按末维计算均方根归一化。与 Qwen 一样，在乘权重之前转回 BF16。"""
    if not x.numel() or not x.ndim or x.size(-1) > 16384:
        raise ValueError("需要非空输入，最后一维不超过 16384")
    _check_norm(weight, x.size(-1), eps)
    _check(x, weight)
    from .norm_rope_kernel import launch_norm

    with torch.cuda.device(x.device):
        return launch_norm(x, weight, eps)


@torch.no_grad()
def apply_rope(q, k, cos, sin, *, q_weight=None, k_weight=None, eps=1e-6):
    """同时旋转 Q、K。传入两组权重时，先在同一内核中逐头做 RMSNorm。"""
    if q.ndim != 4 or k.ndim != 4 or not q.numel() or not k.numel():
        raise ValueError("Q、K 必须是非空四维张量")
    b, n, heads, d = q.shape
    if k.shape[:2] != (b, n) or k.size(-1) != d or heads % k.size(2):
        raise ValueError("Q、K 的批量、长度、头维度必须相同，Q 头数须为 K 头数的倍数")
    if d % 2 or d > 256:
        raise ValueError("头维度必须为不超过 256 的偶数")
    if cos.shape not in ((1, n, d), (b, n, d)) or sin.shape != cos.shape:
        raise ValueError("cos 和 sin 需要相同的 [1 或 batch, tokens, dim] 形状")
    if (q_weight is None) != (k_weight is None):
        raise ValueError("须同时提供 Q 和 K 的 RMSNorm 权重")
    weights = () if q_weight is None else (q_weight, k_weight)
    for weight in weights:
        _check_norm(weight, d, eps)
    _check(q, k, cos, sin, *weights)
    from .norm_rope_kernel import launch_rope

    with torch.cuda.device(q.device):
        return launch_rope(q, k, cos, sin, q_weight, k_weight, eps)
