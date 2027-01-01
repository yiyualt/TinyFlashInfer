# TinyFlashInfer

参考 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，从零实现大模型推理中的 GPU 算子，比较不同实现的耗时、显存占用和吞吐量。

## 总体抽象

| 特性 | 模块 | 核心实现 |
| --- | --- | --- |
| 特性 1 | **[FlashAttention](docs/flash_attention.md)** | Tiling、Online Softmax、Forward（不含 Backward） |
| 特性 2 | **[PagedAttention](docs/paged_attention.md)** | 分页 KV 访问、Batch Prefill、Batch Decode |
| 特性 3 | **[RMSNorm / RoPE](docs/norm_rope.md)** | 算子优化、算子融合 |
| 特性 4 | **[GEMM](docs/gemm.md)** | 矩阵乘法优化、Grouped GEMM |
| 特性 5 | **[Sampling](docs/sampling.md)** | Top-K、Top-P 采样 |

## 端到端实验结果

在单张 NVIDIA RTX PRO 6000 Blackwell Server Edition 上运行 TinyVllm，使用 Qwen3-0.6B、BF16、Batch Size = 1。每个请求输入 32,768 个 token，固定生成 128 个 token。每组预热 2 次，计时 10 次。

TTFT 是首个 token 的时延，TPOT 是首个 token 之后每个输出 token 的平均耗时。吞吐量按总输出 token 数除以总耗时计算。各表独立计时，按表内相同配置对比。

### 特性 1 · FlashAttention

| 方法 | TTFT（ms）↓ | 端到端时延（s）↓ | 输出吞吐量（Tokens/s）↑ | 峰值显存（GiB）↓ |
| --- | ---: | ---: | ---: | ---: |
| Naive Attention | — | — | — | OOM |
| TinyFlashAttention | 1,726.84 | 3.75 | 34.17 | **5.47** |
| 框架默认（SDPA） | **647.29** | **2.73** | **46.97** | **5.47** |

### 特性 2 · PagedAttention

| 方法 | TPOT（ms）↓ | 端到端时延（s）↓ | 输出吞吐量（Tokens/s）↑ | 峰值显存（GiB）↓ |
| --- | ---: | ---: | ---: | ---: |
| TinyVllm | **16.15** | **2.700** | **47.41** | 5.47 |
| TinyVllm + TinyPagedAttention | 18.78 | 3.034 | 42.19 | 5.47 |

### 特性 3 · RMSNorm / RoPE

| 方法 | TTFT（ms）↓ | TPOT（ms）↓ | 端到端时延（s）↓ | 输出吞吐量（Tokens/s）↑ | 峰值显存（GiB）↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyVllm | 648.31 | 16.11 | 2.694 | 47.51 | 5.47 |
| + TinyRMSNorm | 548.80 | 15.51 | 2.519 | 50.81 | 5.46 |
| + TinyRoPE | 616.46 | 16.30 | 2.686 | 47.65 | 5.59 |
| + 两个独立算子 | 517.71 | 14.37 | 2.342 | 54.65 | 5.46 |
| **+ 两个融合算子** | **506.51** | **12.78** | **2.130** | **60.10** | **5.46** |

### 特性 4 · GEMM

三组均开启 RMSNorm / RoPE 融合，只替换每层的线性投影。

| 方法 | TTFT（ms）↓ | TPOT（ms）↓ | 端到端时延（s）↓ | 输出吞吐量（Tokens/s）↑ | 峰值显存（GiB）↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyVllm + 原始 GEMM | 508.15 | **12.29** | **2.069** | **61.88** | **5.46** |
| + TinyGEMM | 508.36 | 19.88 | 3.033 | 42.20 | **5.46** |
| + TinyGroupedGEMM | **506.70** | 17.27 | 2.700 | 47.41 | 5.65 |

### 特性 5 · Sampling

沿用 RMSNorm / RoPE 融合和原始 GEMM。固定温度为 0.8、初始随机种子为 42，分别对比 Top-K（K = 50）和 Top-P（P = 0.9）。

| 方法 | TTFT（ms）↓ | TPOT（ms）↓ | 端到端时延（s）↓ | 输出吞吐量（Tokens/s）↑ | 峰值显存（GiB）↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyVllm + Top-K | 506.10 | 12.49 | 2.092 | 61.18 | 5.46 |
| **TinyVllm + TinySampling Top-K** | 506.07 | **12.35** | **2.074** | **61.72** | 5.46 |
| TinyVllm + Top-P | 506.20 | 12.44 | 2.086 | 61.36 | 5.46 |
| **TinyVllm + TinySampling Top-P** | 506.11 | **12.34** | **2.073** | **61.74** | 5.46 |

## 实现与运行

### FlashAttention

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
        --prompt "$PROMPT" --max-batch-size 1 --block-size 16 --num-blocks 2056 \
        --max-new-tokens 128 --warmup 2 --repeats 10
done
```

示例命令预热 2 轮后计时。固定输出长度，忽略提前结束标记。从请求全部入队开始，记录平均首 token 时延、平均完成时延、总输出 Tokens/s 和 PyTorch 峰值显存（含权重和 KV 池）。计时包含排队，排除模型加载和输入分词。

### PagedAttention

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

### RMSNorm / RoPE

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

### GEMM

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

### Sampling

[需求设计](docs/sampling.md) · [采样接口与 PyTorch 对照](tinyflashinfer/sampling.py) · [Triton 内核](tinyflashinfer/sampling_kernel.py) · [TinyVllm 采样接口](https://github.com/yiyualt/TinyInfer-vLLM/commit/1752bf65f045400e3aa36ec1964cf69831e643d4)

使用包含 `sampler` 参数的 TinyVllm 调度器。默认 `--sampling greedy` 继续选最高分的 token。随机采样支持 `torch` 和 `tiny`，两者均用 PyTorch 选择候选并生成随机数，后者用 Triton 融合温度缩放、累计权重计算、Top-P 截断和抽样。

| 采样策略 | 参数 |
| --- | --- |
| Top-K | `--top-k 50 --top-p 1` |
| Top-P | `--top-k 0 --top-p 0.9` |
| 先 Top-K，再 Top-P | `--top-k 50 --top-p 0.9` |

以下示例沿用 Qwen3 的融合 RMSNorm / RoPE、原始 GEMM 和默认 Attention。对照时仅切换采样后端。温度为 0 或 K 为 1 时直接使用贪心解码。

```bash
for mode in torch tiny; do
    for strategy in top-k top-p; do
        if [ "$strategy" = top-k ]; then
            k=50 p=1
        else
            k=0 p=0.9
        fi
        python -m tinyflashinfer.compare --backend default --decode-backend default \
            --norm-rope fused --gemm default --sampling "$mode" \
            --top-k "$k" --top-p "$p" --temperature 0.8 --seed 42 \
            --model "$MODEL" --prompt "$PROMPT" --max-batch-size 1 \
            --block-size 16 --num-blocks 2056 --max-new-tokens 128 --warmup 2 --repeats 10
    done
done
```
