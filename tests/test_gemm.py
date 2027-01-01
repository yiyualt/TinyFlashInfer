import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from tests.test_tinyvllm import build_model
from tinyflashinfer import gemm, grouped_gemm
from tinyflashinfer.tinyvllm import PrefillModel

CUDA = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


class GemmTests(unittest.TestCase):
    def test_input_contract(self):
        x, w = torch.ones(3, 5), torch.ones(9, 5)
        with self.assertRaisesRegex(ValueError, "数量"):
            grouped_gemm(x, (w, w), (None,))
        with self.assertRaisesRegex(ValueError, "至少一组"):
            grouped_gemm(x, ())
        with self.assertRaisesRegex(ValueError, "输入维度"):
            grouped_gemm(x, (w, w.T))
        with self.assertRaisesRegex(ValueError, "偏置长度"):
            gemm(x, w, torch.ones(5))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            gemm(x, w)
        model = build_model(Qwen3Config, Qwen3ForCausalLM)
        with self.assertRaisesRegex(ValueError, "GEMM"):
            PrefillModel(model, "default", gemm="unknown")

    @unittest.skipUnless(CUDA, "需要 CUDA BF16")
    def test_grouped_and_single_vs_fp32(self):
        torch.manual_seed(22)

        def rand(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

        # 覆盖单行、短批、最后一组行块不足 8 块、M/N/K 尾部和混合偏置。
        for batch, seq, k in [(1, 1, 1024), (2, 3, 97), (2, 23, 64), (2, 515, 71)]:
            x = rand(batch, seq, k)
            weights = (rand(147, k), rand(55, k), rand(55, k))
            biases = (rand(147), None, rand(55))
            ys = grouped_gemm(x, weights, biases)
            self.assertEqual(len(ys), 3)
            for y, w, bias in zip(ys, weights, biases):
                ref = F.linear(
                    x.float(), w.float(), None if bias is None else bias.float()
                )
                self.assertTrue(y.is_contiguous())
                self.assertEqual(y.dtype, torch.bfloat16)
                torch.testing.assert_close(y.float(), ref, atol=0.01, rtol=0.01)
                torch.testing.assert_close(y, gemm(x, w, bias), atol=0, rtol=0)

    @torch.inference_mode()
    def test_projection_routing(self):
        def reference(x, weights, biases):
            return tuple(F.linear(x, w, b) for w, b in zip(weights, biases))

        for config, cls in [
            (Qwen2Config, Qwen2ForCausalLM),
            (Qwen3Config, Qwen3ForCausalLM),
        ]:
            model = build_model(config, cls)
            ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
            expected = model(ids, use_cache=False).logits
            for mode, single, groups in [
                ("tiny", 14, []),
                ("grouped", 4, [3, 2, 3, 2]),
            ]:
                with (
                    self.subTest(model=cls.__name__, mode=mode),
                    patch("tinyflashinfer.qwen.gemm", side_effect=F.linear) as linear,
                    patch(
                        "tinyflashinfer.qwen.grouped_gemm", side_effect=reference
                    ) as multi,
                ):
                    wrapped = PrefillModel(model, "default", gemm=mode)
                    torch.testing.assert_close(
                        wrapped.model(ids, use_cache=False).logits, expected
                    )
                    torch.testing.assert_close(
                        model(ids, use_cache=False).logits, expected
                    )
                    self.assertEqual(linear.call_count, single)
                    self.assertEqual(
                        [len(call.args[1]) for call in multi.call_args_list], groups
                    )
                    self.assertIs(wrapped.model.lm_head.weight, model.lm_head.weight)

    @unittest.skipUnless(CUDA and find_spec("generate"), "需要 CUDA BF16 和 TinyVllm")
    @torch.inference_mode()
    def test_tinyvllm_projection_cache(self):
        from generate import Request, forward_batch

        def run(model, norm, mode):
            engine = PrefillModel(model, "default", norm_rope=norm, gemm=mode)
            pool = SimpleNamespace(
                storage=torch.zeros(
                    2, 2, 2, 8, 2, 16, device="cuda", dtype=model.dtype
                ),
                block_size=8,
                block_table=lambda rid: (rid,),
                blocks_for=lambda width: 1,
            )
            reqs = [Request(0, [1, 2, 3], 3, 1), Request(1, [4], 3, 1)]
            first = forward_batch(engine, reqs, pool, 0, prefill=True)
            for req, token in zip(reqs, first):
                req.output_ids.append(token)
            second = forward_batch(engine, reqs, pool, 0, prefill=False)
            return first, second, pool.storage

        for config, cls, norm in [
            (Qwen2Config, Qwen2ForCausalLM, "default"),
            (Qwen3Config, Qwen3ForCausalLM, "fused"),
        ]:
            model = build_model(config, cls).to("cuda", torch.bfloat16)
            expected = run(model, norm, "default")
            for mode in ("tiny", "grouped"):
                with self.subTest(model=cls.__name__, mode=mode):
                    actual = run(model, norm, mode)
                    self.assertEqual(actual[:2], expected[:2])
                    torch.testing.assert_close(
                        actual[2], expected[2], atol=0.032, rtol=0.016
                    )
