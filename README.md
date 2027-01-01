# TinyFlashInfer

参考 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，从零实现大模型推理中的 GPU 算子，比较不同实现的耗时、显存占用和吞吐量。

## 五个特性

| 特性 | 核心实现 |
| --- | --- |
| [FlashAttention](docs/flash_attention.md) | Prefill 前向、分块计算、Online Softmax、Triton 算子融合 |
| PagedAttention | 按块表直接读取 KV Cache、批量 Prefill 和 Decode |
| RMSNorm / RoPE | 优化归一化和旋转位置编码，探索算子融合 |
| GEMM | 矩阵乘法优化、Grouped GEMM |
| Sampling | Top-K 和 Top-P 采样 |

## FlashAttention

[需求设计](docs/flash_attention.md) · [Naive 与前向接口](tinyflashinfer/attention.py) · [Triton 内核](tinyflashinfer/kernel.py) · [TinyVllm 接入](tinyflashinfer/tinyvllm.py)

仅在 Prefill 阶段切换 `naive`、`tiny` 和 `default`。Decode 一律使用原模型后端。当前适配全注意力的 Qwen2、Qwen3 稠密模型，要求单线程调度。使用支持 BF16 的 CUDA GPU、PyTorch 及其匹配的 Triton，Transformers 适配版本为 5.15.1。

将 [TinyVllm](https://github.com/yiyualt/TinyInfer-vLLM/tree/a7f0b718ae681d4c60c0094083c02e569038418f) 特性 6 中包含 `generate.py` 的目录加入 `PYTHONPATH`，在本仓库根目录运行正确性测试。没有 CUDA 时跳过 GPU 用例。

```bash
export PYTHONPATH="/path/to/kv_pool:${PYTHONPATH}"
python -m unittest discover -v
```

端到端对比时，将 `MODEL` 设为模型路径，`PROMPT` 设为相同的提示词。可重复传入 `--prompt`，将多个请求同时入队。

```bash
for backend in naive tiny default; do
    python -m tinyflashinfer.compare --backend "$backend" --model "$MODEL" \
        --prompt "$PROMPT" --max-new-tokens 32 --repeats 3
done
```

各组预热一轮后计时。固定输出长度，忽略提前结束标记。从请求全部入队开始，记录平均首 token 时延、平均完成时延、总输出 Tokens/s 和 PyTorch 峰值显存（含权重和 KV 池）。计时包含排队，排除模型加载和输入分词。
