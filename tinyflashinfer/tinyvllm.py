"""TinyVllm 单线程 Scheduler 的 Prefill 接口。Decode 沿用模型加载时的后端。"""

from torch import nn
from transformers import AttentionInterface

from .attention import flash_attention, naive_attention


def _interface(operator):
    def forward(module, query, key, value, attention_mask, *, scaling=None, **kwargs):
        if kwargs.get("sliding_window") is not None:
            raise ValueError("当前仅支持完整的因果注意力")
        out = operator(query, key, value, mask=attention_mask, scale=scaling)
        # Transformers 的注意力接口返回 [batch, tokens, heads, dim]。
        return out.transpose(1, 2), None

    return forward


AttentionInterface.register("tinyflashinfer_naive", _interface(naive_attention))
AttentionInterface.register("tinyflashinfer_tiny", _interface(flash_attention))


class PrefillModel(nn.Module):
    """包装同一份模型和权重。只在整段 Prefill 期间切换注意力。"""

    def __init__(self, model, backend):
        super().__init__()
        if backend not in ("default", "naive", "tiny"):
            raise ValueError("backend 必须为 default、naive 或 tiny")
        self.model = model
        self.backend = backend
        self.config = model.config
        self.generation_config = model.generation_config
        if backend != "default":
            if self.config.model_type not in ("qwen2", "qwen3"):
                raise ValueError("当前接入支持 Qwen2 和 Qwen3 稠密模型")
            if any(kind != "full_attention" for kind in self.config.layer_types):
                raise ValueError("当前不支持滑动窗口或混合注意力层")

    def forward(self, *, past_key_values, attention_mask, **kwargs):
        if self.backend == "default" or not past_key_values.prefill:
            return self.model(
                past_key_values=past_key_values, attention_mask=attention_mask, **kwargs
            )

        # 传入已有的二维有效位，避免 Transformers 提前生成四维因果掩码。
        original = self.config._attn_implementation
        try:
            self.config._attn_implementation = "tinyflashinfer_" + self.backend
            return self.model(
                past_key_values=past_key_values,
                attention_mask={"full_attention": attention_mask},
                **kwargs,
            )
        finally:
            self.config._attn_implementation = original
