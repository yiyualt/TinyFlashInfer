# RMSNorm / RoPE 需求设计

## 目标

在 TinyVllm 的 Prefill 和 Decode 中替换 Qwen 的归一化与旋转位置编码。Qwen3 每层先对 Q、K 各做一次 RMSNorm，再分别旋转。融合版一次启动 Triton 内核处理两者，省去归一化后的 Q、K 中间张量写回显存和随后的读取。保留原有的投影、位置计算、KV Cache、Attention 后端与调度器。

## 计算

- RMSNorm 沿最后一维计算 `x * rsqrt(mean(x²) + eps) * weight`。输入和权重为 CUDA BF16，均方使用 FP32。沿用模型的 eps 和乘权重前的 BF16 舍入。支持末维 1 到 16,384。
- RoPE 接收投影后的连续 Q、K，形状均为 `[batch, tokens, heads, dim]`，允许不同头数。将每个头拆成前后两半，按 `x * cos + concat(-后半, 前半) * sin` 旋转。头维度为不超过 256 的正偶数。位置由模型提供，允许批次共享或每条请求独立的位置。
- 融合版直接将归一化结果交给同一内核里的旋转计算。K 旋转后写入 KV 池，V 保持原样。输入层、注意力后和最终输出的 RMSNorm 仍各自执行。Qwen2 没有 Q/K 归一化，只支持原始、单独替换和分别执行。

## 验收

1. 对照 PyTorch 参考结果，检查零向量、小数值、非二次幂维度、分组查询和变长批次。比较融合与分别执行的 BF16 结果。
2. 复用 TinyVllm 的批处理接口，检查 Prefill 和 Decode 的生成 token 与各层 KV 内容。原始模型可继续运行。
3. 性能实验固定 Qwen3、请求与显存池。先分别替换两项，再比较两项独立执行与融合执行。记录 TTFT、TPOT、端到端时延、输出 Tokens/s 和峰值显存。
