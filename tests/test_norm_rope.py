import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from tests.test_tinyvllm import build_model
from tinyflashinfer import apply_rope, rms_norm
from tinyflashinfer.tinyvllm import PrefillModel

CUDA = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def norm_ref(x, weight, eps):
    values = x.float()
    inv = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return weight * (values * inv).to(x.dtype)


def rope_ref(q, k, cos, sin, *, q_weight=None, k_weight=None, eps=1e-6):
    def rotate(x, weight):
        if weight is not None:
            x = norm_ref(x, weight, eps)
        left, right = x.chunk(2, -1)
        return x * cos[:, :, None] + torch.cat((-right, left), -1) * sin[:, :, None]

    return rotate(q, q_weight), rotate(k, k_weight)


class NormRopeTests(unittest.TestCase):
    def test_input_contract(self):
        q = torch.ones(2, 3, 4, 16)
        k, cos, w = q[:, :, :2], q[:, :, 0], torch.ones(16)
        with self.assertRaisesRegex(ValueError, "权重长度"):
            rms_norm(q, w[:8])
        with self.assertRaisesRegex(ValueError, "eps"):
            rms_norm(q, w, 0)
        with self.assertRaisesRegex(ValueError, "偶数"):
            apply_rope(q[..., :-1], k[..., :-1], cos, cos)
        with self.assertRaisesRegex(ValueError, "同时"):
            apply_rope(q, k, cos, cos, q_weight=w)
        with self.assertRaisesRegex(ValueError, "cos"):
            apply_rope(q, k, cos, cos[:1])
        with self.assertRaisesRegex(ValueError, "CUDA"):
            apply_rope(q, k, cos, cos)

    @unittest.skipUnless(CUDA, "需要 CUDA BF16")
    def test_rms_norm(self):
        torch.manual_seed(41)
        for d in (16, 128, 1024, 1536, 4096):
            x = torch.randn(2, 7, d, device="cuda", dtype=torch.bfloat16)
            x[0, 0].zero_()
            x[0, 1].mul_(1e-4)
            w = torch.randn_like(x[0, 0])
            torch.testing.assert_close(
                rms_norm(x, w, 1e-5), norm_ref(x, w, 1e-5), atol=0.016, rtol=0.016
            )

    @unittest.skipUnless(CUDA, "需要 CUDA BF16")
    def test_rope_and_fusion(self):
        torch.manual_seed(23)
        for n, d, batches in [(1, 128, 2), (17, 80, 1), (9, 16, 2)]:
            q = torch.randn(2, n, 4, d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn_like(q[:, :, :2]).contiguous()
            angle = torch.randn(batches, n, d // 2, device="cuda").repeat(1, 1, 2)
            cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
            qw, kw = torch.randn_like(q[0, 0, 0]), torch.randn_like(k[0, 0, 0])
            args = {"q_weight": qw, "k_weight": kw, "eps": 1e-5}
            separate = apply_rope(
                rms_norm(q, qw, 1e-5), rms_norm(k, kw, 1e-5), cos, sin
            )
            fused = apply_rope(q, k, cos, sin, **args)
            torch.testing.assert_close(fused, separate, atol=0, rtol=0)
            torch.testing.assert_close(
                fused, rope_ref(q, k, cos, sin, **args), atol=0.032, rtol=0.016
            )
            torch.testing.assert_close(
                apply_rope(q, k, cos, sin), rope_ref(q, k, cos, sin), atol=0, rtol=0
            )

    @torch.inference_mode()
    def test_routing_without_modifying_original(self):
        model = build_model(Qwen3Config, Qwen3ForCausalLM)
        ids = torch.tensor([[2, 4, 6], [1, 3, 5]])
        expected = model(ids, use_cache=False).logits
        for mode, norms, rotations in [
            ("rmsnorm", 9, 0),
            ("rope", 0, 2),
            ("separate", 9, 2),
            ("fused", 5, 2),
        ]:
            with (
                self.subTest(mode=mode),
                patch("tinyflashinfer.qwen.rms_norm", side_effect=norm_ref) as norm,
                patch("tinyflashinfer.qwen.apply_rope", side_effect=rope_ref) as rope,
            ):
                adapted = PrefillModel(model, "default", norm_rope=mode).model
                self.assertIs(adapted.model.norm.weight, model.model.norm.weight)
                torch.testing.assert_close(
                    adapted(ids, use_cache=False).logits, expected
                )
                torch.testing.assert_close(model(ids, use_cache=False).logits, expected)
                self.assertEqual((norm.call_count, rope.call_count), (norms, rotations))
                if rotations:
                    self.assertEqual(
                        "q_weight" in rope.call_args.kwargs, mode == "fused"
                    )
        with self.assertRaisesRegex(ValueError, "Qwen2"):
            PrefillModel(
                build_model(Qwen2Config, Qwen2ForCausalLM), "default", norm_rope="fused"
            )

    @unittest.skipUnless(CUDA and find_spec("generate"), "需要 CUDA BF16 和 TinyVllm")
    @torch.inference_mode()
    def test_tinyvllm_prefill_decode(self):
        from generate import Request, forward_batch

        def run(model, mode):
            engine = PrefillModel(model, "default", norm_rope=mode)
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

        for config, cls in [
            (Qwen3Config, Qwen3ForCausalLM),
            (Qwen2Config, Qwen2ForCausalLM),
        ]:
            model = build_model(config, cls).to("cuda", torch.bfloat16)
            expected = run(model, "default")
            modes = ["rmsnorm", "rope", "separate"]
            if config is Qwen3Config:
                modes.append("fused")
            for mode in modes:
                with self.subTest(model=cls.__name__, mode=mode):
                    actual = run(model, mode)
                    self.assertEqual(actual[:2], expected[:2])
                    torch.testing.assert_close(
                        actual[2], expected[2], atol=0.032, rtol=0.016
                    )
