# TinyFlashInfer

参考 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，从零实现大模型推理中的 GPU 算子，比较不同实现的耗时、显存占用和吞吐量。

## 五个特性

| 特性 | 核心实现 |
| --- | --- |
| [FlashAttention](docs/flash_attention.md) | Prefill 前向、分块计算、Online Softmax、Triton 算子融合 |
| [PagedAttention](docs/paged_attention.md) | 按块表直接读取 KV Cache、批量 Prefill 和 Decode |
| [RMSNorm / RoPE](docs/norm_rope.md) | 逐行归一化、Q/K 旋转、融合 Q/K 归一化与旋转 |
| [GEMM](docs/gemm.md) | 分块矩阵乘法、单行 GEMV、共享输入的 Grouped GEMM |
| [Sampling](docs/sampling.md) | 温度缩放、Top-K、Top-P 和联合采样 |

## FlashAttention

[需求设计](docs/flash_attention.md) · [Naive 与前向接口](tinyflashinfer/attention.py) · [Triton 内核](tinyflashinfer/kernel.py) · [TinyVllm 接入](tinyflashinfer/tinyvllm.py)

本组对照仅在 Prefill 阶段切换 `naive`、`tiny` 和 `default`。Decode 一律使用原模型后端。当前适配全注意力的 Qwen2、Qwen3 稠密模型，要求单线程调度。使用支持 BF16 的 CUDA GPU、PyTorch 及其匹配的 Triton，Transformers 适配版本为 5.15.1。

将 [TinyVllm](https://github.com/yiyualt/TinyInfer-vLLM/tree/1752bf65f045400e3aa36ec1964cf69831e643d4) 特性 6 中包含 `generate.py` 的目录加入 `PYTHONPATH`，在本仓库根目录运行正确性测试。没有 CUDA 时跳过 GPU 用例。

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

各组默认预热一轮后计时。固定输出长度，忽略提前结束标记。从请求全部入队开始，记录平均首 token 时延、平均完成时延、总输出 Tokens/s 和 PyTorch 峰值显存（含权重和 KV 池）。计时包含排队，排除模型加载和输入分词。

## PagedAttention

[需求设计](docs/paged_attention.md) · [块表与前向接口](tinyflashinfer/paged.py) · [分页计算与分段合并](tinyflashinfer/paged_kernel.py) · [TinyVllm 接入](tinyflashinfer/tinyvllm.py)

TinyVllm 第 6 项原先在每层 Decode 时先取出全部历史 K、V，再交给框架计算。分页模式从已上传的槽号中提取块表，每批构建一次。每层写入新 token 后，Triton 直接按块表读取物理页，支持不同长度的请求共用一个批次。

用 `--backend` 选择 Prefill，用 `--decode-backend` 选择 Decode。沿用上面的环境配置，以下示例固定默认 Prefill，只切换 Decode。单条 32,768 token 的输入加 128 token 的输出需要 2,056 个 16 token 的块。

```bash
for decode in default paged; do
    python -m tinyflashinfer.compare --backend default --decode-backend "$decode" \
        --model "$MODEL" --prompt "$PROMPT" --max-batch-size 1 \
        --block-size 16 --num-blocks 2056 --max-new-tokens 128 --warmup 2 --repeats 10
done
```

重点观察 `tpot_ms`，即首 token 之后平均每个输出 token 的耗时。仅生成一个 token 时该值为 `N/A`。要单独测试分页 Prefill，使用 `--backend paged --decode-backend default`。

## RMSNorm / RoPE

[需求设计](docs/norm_rope.md) · [前向接口](tinyflashinfer/norm_rope.py) · [Triton 内核](tinyflashinfer/norm_rope_kernel.py) · [Qwen 接入](tinyflashinfer/qwen.py)

通过 `--norm-rope` 同时控制 Prefill 和 Decode 中的归一化与旋转位置编码。默认沿用模型原始实现。以下五组固定使用相同的 Attention 后端。

| 模式 | RMSNorm | RoPE |
| --- | --- | --- |
| `default` | 原始 | 原始 |
| `rmsnorm` | Triton | 原始 |
| `rope` | 原始 | Triton 同时旋转 Q、K |
| `separate` | Triton | Triton 单独执行旋转 |
| `fused` | Triton | 将 Q、K 的逐头归一化和旋转合并到一次内核调用 |

使用 Qwen3 运行以下对照。Qwen2 没有 Q/K 归一化，跳过 `fused`。

```bash
for mode in default rmsnorm rope separate fused; do
    python -m tinyflashinfer.compare --backend default --decode-backend default \
        --norm-rope "$mode" --model "$MODEL" --prompt "$PROMPT" --max-batch-size 1 \
        --block-size 16 --num-blocks 2056 --max-new-tokens 128 --warmup 2 --repeats 10
done
```

## GEMM

[需求设计](docs/gemm.md) · [线性投影接口](tinyflashinfer/gemm.py) · [Triton 内核](tinyflashinfer/gemm_kernel.py) · [Qwen 接入](tinyflashinfer/qwen.py)

`--gemm` 同时控制 Prefill 和 Decode 中每层的 7 个线性投影。词表输出层保持原样。

| 模式 | 线性投影 |
| --- | --- |
| `default` | PyTorch 原始线性层 |
| `tiny` | 逐个执行 Triton 投影 |
| `grouped` | Q/K/V 一组，Gate/Up 一组，O 和 Down 各自执行 |

对照时使用 Qwen3，三组均开启上一项的 RMSNorm 与 RoPE 融合。若使用 Qwen2，将 `--norm-rope` 设为 `separate` 或 `default`。

```bash
for mode in default tiny grouped; do
    python -m tinyflashinfer.compare --backend default --decode-backend default \
        --norm-rope fused --gemm "$mode" --model "$MODEL" --prompt "$PROMPT" \
        --max-batch-size 1 --block-size 16 --num-blocks 2056 \
        --max-new-tokens 128 --warmup 2 --repeats 10
done
```

## Sampling

[需求设计](docs/sampling.md) · [采样接口与 PyTorch 对照](tinyflashinfer/sampling.py) · [Triton 内核](tinyflashinfer/sampling_kernel.py) · [TinyVllm 采样接口](https://github.com/yiyualt/TinyInfer-vLLM/commit/1752bf65f045400e3aa36ec1964cf69831e643d4)

使用包含 `sampler` 参数的 TinyVllm 调度器。默认 `--sampling greedy` 继续选最高分的 token。随机采样支持 `torch` 和 `tiny`，两者均用 PyTorch 选择候选并生成随机数，后者用 Triton 融合温度缩放、累计权重计算、Top-P 截断和抽样。

| 采样策略 | 参数 |
| --- | --- |
| Top-K | `--top-k 50 --top-p 1` |
| Top-P | `--top-k 0 --top-p 0.9` |
| 先 Top-K，再 Top-P | `--top-k 50 --top-p 0.9` |

联合采样示例沿用 Qwen3 的融合 RMSNorm / RoPE、原始 GEMM 和默认 Attention。对照时仅切换采样后端。温度为 0 或 K 为 1 时直接使用贪心解码。

```bash
for mode in torch tiny; do
    python -m tinyflashinfer.compare --backend default --decode-backend default \
        --norm-rope fused --gemm default --sampling "$mode" \
        --top-k 50 --top-p 0.9 --temperature 0.8 --seed 42 \
        --model "$MODEL" --prompt "$PROMPT" --max-batch-size 1 \
        --block-size 16 --num-blocks 2056 --max-new-tokens 128 --warmup 2 --repeats 10
done
```
