"""按实例替换 Qwen 推理算子，保持原模型与 Transformers 全局函数不变。"""

from copy import deepcopy
from types import MethodType

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .norm_rope import apply_rope, rms_norm

MODES = ("default", "rmsnorm", "rope", "separate", "fused")


def _norm_forward(self, hidden_states):
    return rms_norm(hidden_states, self.weight, self.variance_epsilon)


def _attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
    # Transformers 5.15.1。只替换投影之后、写 KV 之前的 Q/K 处理。
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q = self.q_proj(hidden_states).view(shape)
    k = self.k_proj(hidden_states).view(shape)
    v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    weights = {}
    if hasattr(self, "q_norm"):
        if self.fuse_qk_norm:
            weights = {
                "q_weight": self.q_norm.weight,
                "k_weight": self.k_norm.weight,
                "eps": self.q_norm.variance_epsilon,
            }
        else:
            q, k = self.q_norm(q), self.k_norm(k)
    q, k = apply_rope(q, k, *position_embeddings, **weights)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)

    attention = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, self.eager_forward
    )
    out, scores = attention(
        self,
        q,
        k,
        v,
        attention_mask,
        dropout=0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    return self.o_proj(out.reshape(*hidden_states.shape[:-1], -1).contiguous()), scores


def adapt_qwen(model, mode):
    if mode not in MODES:
        raise ValueError(f"未知 RMSNorm / RoPE 模式 {mode}")
    if mode == "default":
        return model
    if model.training:
        raise ValueError("仅支持推理，请先调用 model.eval()")
    if model.config.model_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
    elif model.config.model_type == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

        if mode == "fused":
            raise ValueError("Qwen2 没有 Q/K RMSNorm，请用 separate")
    else:
        raise ValueError("仅支持 Qwen2 和 Qwen3")

    # 复制模块结构，复用所有参数和缓冲区。多组对照不会互相修改 forward。
    shared = {id(t): t for t in model.parameters()}
    shared.update({id(t): t for t in model.buffers()})
    adapted = deepcopy(model, shared)
    norms = [adapted.model.norm]
    for layer in adapted.model.layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
        attn = layer.self_attn
        if hasattr(attn, "q_norm"):
            if mode != "fused":
                norms.extend((attn.q_norm, attn.k_norm))
            elif attn.q_norm.variance_epsilon != attn.k_norm.variance_epsilon:
                raise ValueError("融合模式要求 Q、K 的 eps 相同")
        if mode != "rmsnorm":
            attn.fuse_qk_norm = mode == "fused"
            attn.eager_forward = eager_attention_forward
            attn.forward = MethodType(_attention_forward, attn)
    if mode != "rope":
        for norm in norms:
            norm.forward = MethodType(_norm_forward, norm)
    return adapted
