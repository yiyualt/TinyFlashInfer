import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from tests.test_tinyvllm import build_model
from tinyflashinfer import paged_attention
from tinyflashinfer.tinyvllm import PagedCache, PrefillModel

CUDA = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def reference(q, k, v, table, lengths):
    """独立参照，按请求读回有效 KV，使用 FP32 SDPA 和显式因果位置。"""
    out = torch.zeros_like(q, dtype=torch.float32)
    for i, length in enumerate(lengths.tolist()):
        if not length:
            continue
        tokens = min(q.size(2), length)
        blocks = table[i, : (length + k.size(1) - 1) // k.size(1)]
        groups = q.size(1) // k.size(2)
        keys, values = [
            pages[blocks]
            .flatten(0, 1)[:length]
            .transpose(0, 1)
            .repeat_interleave(groups, 0)
            for pages in (k, v)
        ]
        end = torch.arange(length - tokens, length, device=q.device)
        mask = torch.arange(length, device=q.device)[None, :] <= end[:, None]
        out[i, :, -tokens:] = F.scaled_dot_product_attention(
            q[i, :, -tokens:].float(), keys.float(), values.float(), attn_mask=mask
        )
    return out


class PagedTests(unittest.TestCase):
    def test_input_contract(self):
        q = torch.zeros(2, 4, 1, 16)
        k = torch.zeros(4, 3, 2, 16)
        table = torch.zeros(2, 2, dtype=torch.long)
        lengths = torch.ones(2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "KV 头数"):
            paged_attention(q[:, :3], k, k, table, lengths)
        with self.assertRaisesRegex(ValueError, "块表"):
            paged_attention(q, k, k, table[:1], lengths)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            paged_attention(q, k, k, table, lengths)

    @unittest.skipUnless(CUDA, "需要 CUDA BF16")
    def test_scrambled_pages(self):
        torch.manual_seed(51)
        # 查询数、头维度、块大小、有效长度、每个 KV 头对应的查询头数。
        for n, d, size, lens, group in [
            (1, 16, 3, [10, 1, 0], 2),
            (137, 80, 16, [137, 31, 1, 0], 1),
            (7, 128, 32, [23, 133, 6], 4),
            (1, 128, 16, [1239, 1024, 2, 0], 2),
            (1, 128, 16, [32895, 513, 1], 2),
        ]:
            with self.subTest(n=n, d=d, size=size):
                b = len(lens)
                cols = (max(lens) + size - 1) // size
                table = torch.randperm(b * cols).view(b, cols)
                # 空块和尾块未写入的位置填 NaN，检测任何越界读取。
                pages = torch.full(
                    (2, b * cols, size, 2, d), torch.nan, dtype=torch.bfloat16
                )
                for row, length in enumerate(lens):
                    indices = torch.arange(length)
                    pages[:, table[row, indices // size], indices % size] = torch.randn(
                        2, length, 2, d, dtype=torch.bfloat16
                    )
                    table[row, (length + size - 1) // size :] = -1
                k, v = pages.cuda()
                q = torch.randn(
                    b, n, 2 * group, d, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)
                table = table.cuda() if max(lens) > 32768 else table.cuda().int()
                lengths = torch.tensor(lens, device="cuda")
                actual = paged_attention(q, k, v, table, lengths)
                expected = reference(q, k, v, table, lengths)
                torch.testing.assert_close(
                    actual.float(), expected, atol=0.02, rtol=0.02
                )


@unittest.skipUnless(find_spec("generate"), "需要 TinyVllm 特性 6")
class PagedCacheTests(unittest.TestCase):
    def test_page_mapping_and_in_place_writes(self):
        from generate import BatchKVCache, Request

        pool = SimpleNamespace(
            storage=torch.full((2, 2, 5, 2, 1, 8), -1.0),
            block_size=2,
            block_table=lambda rid: ((3, 0), (4,))[rid],
            blocks_for=lambda width: (width + 1) // 2,
        )
        reqs = [Request(0, [1, 2, 3, 4], 2, 3), Request(1, [5, 6], 2, 2)]
        prefill = PagedCache(BatchKVCache(pool, reqs, True))
        k = torch.arange(64, dtype=torch.float32).view(2, 1, 4, 8)
        prefill.update(k, -k, 1)
        for req in reqs:
            req.output_ids.append(7)
        # 新 token 跨过页尾，调度器在 Decode 前为两条请求各追加一块。
        pool.block_table = ((3, 0, 2), (4, 1)).__getitem__
        batch = BatchKVCache(pool, reqs, False)
        decode = PagedCache(batch)
        table, lengths = decode.metadata
        self.assertEqual(table.tolist(), [[3, 0, 2], [4, 1, -1]])
        self.assertEqual(lengths.tolist(), [5, 3])
        new = torch.ones(2, 1, 1, 8)
        with patch.object(
            batch, "update", side_effect=AssertionError("不应调用稠密读取")
        ):
            keys, values = decode.update(new, -new, 1)
        self.assertEqual(keys.data_ptr(), pool.storage[1, 0].data_ptr())
        self.assertEqual(values.data_ptr(), pool.storage[1, 1].data_ptr())
        torch.testing.assert_close(keys[3, :, 0], k[0, 0, :2])
        torch.testing.assert_close(keys[0, :, 0], k[0, 0, 2:])
        torch.testing.assert_close(keys[4, :, 0], k[1, 0, 2:])
        torch.testing.assert_close(keys[[2, 1], 0, 0], new[:, 0, 0])
        torch.testing.assert_close(values[[2, 1], 0, 0], -new[:, 0, 0])
        self.assertTrue((pool.storage[0] == -1).all())

    @unittest.skipUnless(CUDA, "需要 CUDA BF16")
    def test_real_scheduler(self):
        from generate import Scheduler

        tokenizer = SimpleNamespace(
            eos_token_id=None,
            pad_token_id=0,
            encode=lambda p: list(map(int, p.split())),
            decode=lambda ids, **kwargs: tuple(ids),
        )
        for config, cls in [
            (Qwen2Config, Qwen2ForCausalLM),
            (Qwen3Config, Qwen3ForCausalLM),
        ]:
            model = build_model(config, cls).to("cuda", torch.bfloat16)
            original = model.config._attn_implementation

            def run(prefill, decode, model=model, original=original):
                scheduler = Scheduler(
                    PrefillModel(model, prefill, decode_backend=decode),
                    tokenizer,
                    2,
                    block_size=2,
                    num_blocks=6,
                )
                scheduler.stop_ids.clear()
                scheduler.add_request("2 3 4", 4)
                scheduler.add_request("5", 2)
                scheduler.add_request("6 7", 3)
                outputs = {}
                while scheduler.has_work:
                    outputs.update(scheduler.step())
                self.assertEqual(scheduler.pool.num_free_blocks, 6)
                self.assertEqual(model.config._attn_implementation, original)
                return outputs

            expected = run("default", "default")
            for prefill, decode in [
                ("default", "paged"),
                ("paged", "default"),
                ("paged", "paged"),
            ]:
                with self.subTest(
                    model=config.__name__, prefill=prefill, decode=decode
                ):
                    self.assertEqual(run(prefill, decode), expected)
