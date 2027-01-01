"""Qwen 线性投影。按 nn.Linear 的 [输出维度, 输入维度] 布局读取权重。"""

import torch


def gemm(x, weight, bias=None):
    """计算 x @ weight.T + bias，保留 x 的全部前导维度。"""
    return grouped_gemm(x, (weight,), (bias,))[0]


@torch.no_grad()
def grouped_gemm(x, weights, biases=None):
    """一次启动计算共享输入的多个投影，分别返回连续输出。仅支持推理。"""
    weights = tuple(weights)
    biases = (None,) * len(weights) if biases is None else tuple(biases)
    if not weights or len(weights) != len(biases):
        raise ValueError("需要至少一组投影，权重和偏置数量必须一致")
    if x.ndim < 2 or not x.numel():
        raise ValueError("输入至少二维且不能为空")
    tensors = [x]
    widths = []
    for w, bias in zip(weights, biases):
        if w.ndim != 2 or not w.numel() or w.size(1) != x.size(-1):
            raise ValueError("权重应为非空的 [输出维度, 输入维度]")
        widths.append(w.size(0))
        tensors.append(w)
        if bias is not None:
            if bias.shape != (w.size(0),):
                raise ValueError("偏置长度必须等于输出维度")
            tensors.append(bias)
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("需要 CUDA BF16 输入")
    if any(t.device != x.device or t.dtype != x.dtype for t in tensors):
        raise ValueError("输入、权重和偏置需要相同设备与类型")
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("输入、权重和偏置必须连续")

    from .gemm_kernel import launch

    with torch.cuda.device(x.device):
        return launch(x, weights, biases, tuple(widths))
