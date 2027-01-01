"""一次为批内每个请求选择一个 token。两种实现使用相同的候选排序和随机数。"""

import math

import torch


@torch.no_grad()
def sample(
    logits, *, top_k=0, top_p=1.0, temperature=1.0, generator=None, backend="tiny"
):
    """输入 [batch, vocab]，输出 [batch] 的 int64 token ID。top_k=0 表示不截断。"""
    if (
        logits.ndim != 2
        or not logits.numel()
        or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("logits 须为非空的 [batch, vocab] FP16、BF16 或 FP32 张量")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k 必须是非负整数")
    if not 0 < top_p <= 1:
        raise ValueError("top_p 应在 (0, 1] 内")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 须为非负有限值")
    if backend not in ("torch", "tiny"):
        raise ValueError("采样后端必须是 torch 或 tiny")
    if temperature == 0 or top_k == 1:
        return logits.argmax(-1)
    if backend == "tiny" and not logits.is_cuda:
        raise ValueError("TinySampling 需要 CUDA 输入")

    # 只截取 K 个候选时避免全词表排序。两组共享同一排序规则，包括同分项。
    if 0 < top_k < logits.size(1):
        scores, ids = torch.topk(logits, top_k, dim=-1, sorted=True)
    else:
        scores, ids = logits.sort(dim=-1, descending=True, stable=True)
    u = torch.rand(
        logits.size(0), dtype=torch.float32, device=logits.device, generator=generator
    )
    if backend == "torch":
        return _reference(scores, ids, u, temperature, top_p)
    from .sampling_kernel import launch

    with torch.cuda.device(logits.device):
        return launch(scores.contiguous(), ids.contiguous(), u, temperature, top_p)


def _reference(scores, ids, u, temperature, top_p):
    # 保留累计概率首次达到 p 的 token，再在保留的总权重上抽样。
    values = scores.float()
    weights = ((values - values[:, :1]) / temperature).exp()
    cdf = weights.cumsum(-1)
    cutoff = (cdf < top_p * cdf[:, -1:]).sum(-1, keepdim=True)
    mass = cdf.gather(1, cutoff)
    choice = (cdf <= u[:, None] * mass).sum(-1, keepdim=True)
    return ids.gather(1, torch.minimum(choice, cutoff)).squeeze(1)
