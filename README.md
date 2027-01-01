# TinyFlashInfer

参考 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，从零实现大模型推理中的 GPU 算子，比较不同实现的耗时、显存占用和吞吐量。

## 计划实现的五个特性

| 特性 | 核心实现 |
| --- | --- |
| FlashAttention | 分块计算（Tiling）、Online Softmax、前向与反向传播 |
| PagedAttention | 按块表直接读取 KV Cache、批量 Prefill 和 Decode |
| RMSNorm / RoPE | 优化归一化和旋转位置编码，探索算子融合 |
| GEMM | 矩阵乘法优化、Grouped GEMM |
| Sampling | Top-K 和 Top-P 采样 |
