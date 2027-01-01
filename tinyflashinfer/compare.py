"""只通过 TinyVllm 的 KV 块调度器做端到端比较。每个进程运行一组。"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .qwen import GEMM_MODES, MODES
from .tinyvllm import PrefillModel


def run_batch(scheduler, prompts, new_tokens):
    for prompt in prompts:
        scheduler.add_request(prompt, new_tokens)
    # 保留请求对象，即使 step() 当轮完成请求，也能看到它生成的首 token。
    pending = {req.request_id: req for req in scheduler._waiting}
    first, finished = [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    while scheduler.has_work:
        completed = scheduler.step()
        # TinyVllm 每轮已调用 .tolist()，新 token 已返回 CPU。
        now = time.perf_counter() - start
        for rid in list(pending):
            if pending[rid].output_ids or rid in completed:
                first.append(now)
                del pending[rid]
        finished.extend([now] * len(completed))
    if len(first) != len(prompts) or len(finished) != len(prompts):
        raise RuntimeError("有请求未记录首 token 或完成时间")
    return first, finished, now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        required=True,
        choices=["naive", "tiny", "default", "paged"],
        help="Prefill 后端",
    )
    parser.add_argument(
        "--decode-backend", choices=["default", "paged"], default="default"
    )
    parser.add_argument("--norm-rope", choices=MODES, default="default")
    parser.add_argument("--gemm", choices=GEMM_MODES, default="default")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=1536)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.max_new_tokens, args.repeats, args.warmup) < 1:
        parser.error("输出长度、预热次数和重复次数必须为正")
    try:
        compare(args)
    except torch.cuda.OutOfMemoryError:
        print(
            f"prefill={args.backend} decode={args.decode_backend} norm_rope={args.norm_rope} gemm={args.gemm} OOM"
        )
        raise SystemExit(1) from None


def compare(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("各组对照需要支持 BF16 的 CUDA GPU")

    # PYTHONPATH 指向 TinyVllm 特性 6 所在目录，直接复用原始调度逻辑。
    from generate import Scheduler

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).cuda()
    print(
        f"prefill={args.backend} decode={args.decode_backend} norm_rope={args.norm_rope} gemm={args.gemm} framework={model.config._attn_implementation}"
    )
    scheduler = Scheduler(
        PrefillModel(
            model,
            args.backend,
            decode_backend=args.decode_backend,
            norm_rope=args.norm_rope,
            gemm=args.gemm,
        ),
        tokenizer,
        args.max_batch_size,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
    )
    # 固定生成长度，让各组执行相同数量的 Decode 步骤。
    scheduler.stop_ids.clear()
    for _ in range(args.warmup):
        run_batch(scheduler, args.prompt, args.max_new_tokens)
    torch.cuda.reset_peak_memory_stats()
    first, finished, seconds = [], [], 0.0
    for _ in range(args.repeats):
        starts, ends, elapsed = run_batch(scheduler, args.prompt, args.max_new_tokens)
        first.extend(starts)
        finished.extend(ends)
        seconds += elapsed
    count = len(finished)
    # 每个请求的首次生成属于 Prefill，其余 token 的时延取平均。
    tpot = "N/A"
    if args.max_new_tokens > 1:
        ms = 1000 * (sum(finished) - sum(first)) / (count * (args.max_new_tokens - 1))
        tpot = f"{ms:.2f}"
    print(
        f"requests={count} ttft_ms={1000 * sum(first) / count:.2f} "
        f"tpot_ms={tpot} e2e_ms={1000 * sum(finished) / count:.2f} "
        f"tokens/s={count * args.max_new_tokens / seconds:.2f} "
        f"peak_GiB={torch.cuda.max_memory_allocated() / 1024**3:.3f}"
    )


if __name__ == "__main__":
    main()
