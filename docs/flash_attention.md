# FlashAttention 需求设计

## 目标

在 TinyVllm 的「显式管理 KV 显存块」场景中，只替换 Prefill 自注意力的前向计算。减少长提示词的中间显存读写，观察首 token 时延（TTFT）和峰值显存。沿用原有调度、KV 写入、Decode、采样和模型权重。

## 三组实现

| 模式 | Prefill | 用途 |
| --- | --- | --- |
| `naive` | 显式计算 QKᵀ、掩码、Softmax 和 PV | 观察完整注意力矩阵的开销 |
| `tiny` | 自研 Triton FlashAttention | 衡量分块融合的收益 |
| `default` | Transformers 原有后端 | 对照实际框架性能，记录后端配置 |

## 接口与实现顺序

`flash_attention(q, k, v, *, causal=True, mask=None, scale=None)` 接收 BF16 张量，形状为 `[批量, 头数, 序列长度, 头维度]`。输出与 Q 同形。支持 MHA 和 GQA，Q 头数须为 KV 头数的整数倍。`mask` 为二维布尔张量，True 表示有效 token，兼容左填充。

1. 用 PyTorch 写 Naive 前向，作为数值参考。
2. 按查询行和键列分块，直接按头索引读取共享的 K、V。
3. 用 Online Softmax 逐块更新每行最大值、归一化分母与加权和。更新最大值时同步缩放旧分母与旧加权和。
4. 在一个 Triton 内核中完成分块、归一化和输出，使用 FP32 累加，避免将完整的序列长度平方矩阵写入显存。

## 验收

- 逐元素核对输出，覆盖非整块序列、左填充、单 token、GQA 与因果掩码。BF16 对照 FP32 参考，绝对与相对容差均为 0.02。全遮蔽行输出零。
- 仅在 TinyVllm 做性能对比。固定模型、请求、输出长度、精度和 KV 池，先预热再计时。每次仅改变 Prefill 实现。记录平均 TTFT、平均端到端时延、总输出吞吐量和单卡峰值显存。显存不足的配置标记 OOM。
- 目标是长提示词下相比 Naive 降低显存和 TTFT。与框架默认实现的差距以实测为准。

本次不涉及反向传播、训练接入、分页 Attention 或独立算子性能实验。
