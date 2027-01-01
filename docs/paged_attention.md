# PagedAttention 需求设计

## 目标

TinyVllm 特性 6 在每层 Decode 时用 `keys[self.slots]` 和 `values[self.slots]` 组装完整的历史 KV。改为让 Triton 内核直接读取物理块，减少临时张量和显存读写。沿用原调度器的块分配、写入位置、释放和异常回滚。

## 数据和计算

- Q 形状为 `[批量, 查询头数, 查询长度, 头维度]`，每层 K 和 V 的形状均为 `[物理块数, 块大小, KV 头数, 头维度]`。输入、输出使用 BF16，累加使用 FP32。
- 块表记录每条请求的逻辑块对应哪个物理块。逻辑位置 `t` 的物理块为 `table[b, t // block_size]`，块内偏移为 `t % block_size`。按请求长度跳过未写入的尾部槽位。
- 批量 Prefill 支持左填充和因果掩码。批量 Decode 每条请求输入一个新 token，同组查询头共用 KV。长序列按区间并行处理，再按各区间的 Softmax 归一化权重合并。
- 仅推理前向。TinyVllm 适配范围沿用特性一的 Qwen2、Qwen3 全注意力稠密模型。

## 验收

对照逐请求取出有效 KV 后的 FP32 注意力结果，检查乱序块、跨块、尾块、变长批次、GQA 和全遮蔽行。验证 Prefill 与 Decode 可独立切换，跨层写入正确，原调度器可复用已释放的块。

后续在 TinyVllm 中固定模型、请求和显存池，先固定默认 Prefill，仅比较默认 Decode 与分页 Decode。重点看每个后续 token 的平均时延（TPOT），同时记录 TTFT、端到端时延、输出 Tokens/s 和峰值显存。分页 Prefill 单独对照。
