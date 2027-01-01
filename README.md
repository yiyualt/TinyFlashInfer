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
