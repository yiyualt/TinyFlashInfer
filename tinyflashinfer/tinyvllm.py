"""TinyVllm 单线程 Scheduler 的 Attention 接口。Prefill 和 Decode 独立选择。"""

from torch import nn
from transformers import AttentionInterface
from transformers.cache_utils import Cache

from .attention import flash_attention, naive_attention
from .paged import page_table, paged_attention
from .qwen import adapt_qwen


def _interface(operator):
    def forward(module, query, key, value, attention_mask, *, scaling=None, **kwargs):
        if kwargs.get("sliding_window") is not None:
            raise ValueError("当前仅支持完整的因果注意力")
        if operator is paged_attention:
            table, lengths = attention_mask
            out = operator(query, key, value, table, lengths, scale=scaling)
        else:
            out = operator(query, key, value, mask=attention_mask, scale=scaling)
        # Transformers 的注意力接口返回 [batch, tokens, heads, dim]。
        return out.transpose(1, 2), None

    return forward


AttentionInterface.register("tinyflashinfer_naive", _interface(naive_attention))
AttentionInterface.register("tinyflashinfer_tiny", _interface(flash_attention))
AttentionInterface.register("tinyflashinfer_paged", _interface(paged_attention))


class PagedCache(Cache):
    """复用本轮的物理池和写入槽位。向注意力层返回原始页视图。"""

    def __init__(self, batch):
        super().__init__(layers=[])
        self.batch = batch
        self.metadata = page_table(batch)

    def get_seq_length(self, layer_idx=0):
        return self.batch.get_seq_length(layer_idx)

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.batch.get_mask_sizes(cache_position, layer_idx)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        batch = self.batch
        keys, values = batch.pool.storage[layer_idx]
        if batch.prefill:
            # 原始 Prefill 只写入有效 token，没有历史 KV 重组。
            batch.update(key_states, value_states, layer_idx)
        else:
            # Decode 每条请求只追加一个 token，跳过原 update 的稠密读取。
            for pool, new in ((keys, key_states), (values, value_states)):
                pool.flatten(0, 1).index_copy_(0, batch.write_slots, new[:, :, 0, :])
        return keys, values


class PrefillModel(nn.Module):
    """复用同一份模型权重。默认 Decode 仍走加载时的框架后端。"""

    def __init__(
        self,
        model,
        backend,
        *,
        decode_backend="default",
        norm_rope="default",
        gemm="default",
    ):
        super().__init__()
        if backend not in ("default", "naive", "tiny", "paged"):
            raise ValueError("backend 必须为 default、naive、tiny 或 paged")
        if decode_backend not in ("default", "paged"):
            raise ValueError("decode_backend 必须为 default 或 paged")
        self.backend = backend
        self.decode_backend = decode_backend
        if (
            backend != "default"
            or decode_backend != "default"
            or norm_rope != "default"
            or gemm != "default"
        ):
            if model.config.model_type not in ("qwen2", "qwen3"):
                raise ValueError("当前接入支持 Qwen2 和 Qwen3 稠密模型")
            if any(kind != "full_attention" for kind in model.config.layer_types):
                raise ValueError("当前不支持滑动窗口或混合注意力层")

        self.model = adapt_qwen(model, norm_rope, gemm)
        self.config = self.model.config
        self.generation_config = self.model.generation_config

    def forward(self, *, past_key_values, attention_mask, **kwargs):
        mode = self.backend if past_key_values.prefill else self.decode_backend
        if mode == "default":
            return self.model(
                past_key_values=past_key_values, attention_mask=attention_mask, **kwargs
            )

        if mode == "paged":
            past_key_values = PagedCache(past_key_values)
            attention_mask = past_key_values.metadata
        # 自定义内核在片上计算因果掩码，按层复用当前批次的有效位或块表。
        original = self.config._attn_implementation
        try:
            self.config._attn_implementation = "tinyflashinfer_" + mode
            return self.model(
                past_key_values=past_key_values,
                attention_mask={"full_attention": attention_mask},
                **kwargs,
            )
        finally:
            self.config._attn_implementation = original
