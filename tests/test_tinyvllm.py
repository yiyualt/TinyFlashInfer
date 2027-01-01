import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from tinyflashinfer.tinyvllm import PrefillModel


def build_model(config, model):
    torch.manual_seed(11)
    return model(
        config(
            vocab_size=32,
            hidden_size=64,
            head_dim=16,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()


@unittest.skipUnless(find_spec("generate"), "请将 TinyVllm 特性 6 目录加入 PYTHONPATH")
class TinyVllmTests(unittest.TestCase):
    def check_backend(self, model, device, backend):
        from generate import Request, forward_batch

        # CPU 用同形张量替代 CUDA 显存池，复用原始 BatchKVCache 和 forward_batch。
        def generate_tokens(mode):
            wrapped = PrefillModel(model, mode)
            original = model.config._attn_implementation
            observed = []

            def record(layer, args):
                observed.append(layer.config._attn_implementation)

            hook = model.model.layers[0].self_attn.register_forward_pre_hook(record)
            pool = SimpleNamespace(
                storage=torch.zeros(
                    2, 2, 2, 8, 2, 16, device=device, dtype=model.dtype
                ),
                block_size=8,
                block_table=lambda rid: (rid,),
                blocks_for=lambda width: 1,
            )
            try:
                requests = [Request(0, [1, 2, 3], 3, 1), Request(1, [4], 3, 1)]
                first = forward_batch(wrapped, requests, pool, 0, prefill=True)
                for req, token in zip(requests, first):
                    req.output_ids.append(token)
                second = forward_batch(wrapped, requests, pool, 0, prefill=False)
            finally:
                hook.remove()
            expected = original if mode == "default" else "tinyflashinfer_" + mode
            self.assertEqual(observed, [expected, original])
            self.assertEqual(model.config._attn_implementation, original)
            return first, second

        self.assertEqual(generate_tokens("default"), generate_tokens(backend))

    def test_real_prefill_and_decode(self):
        for config, model in [
            (Qwen2Config, Qwen2ForCausalLM),
            (Qwen3Config, Qwen3ForCausalLM),
        ]:
            with self.subTest(model=model.__name__):
                self.check_backend(build_model(config, model), "cpu", "naive")

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要 CUDA BF16"
    )
    def test_real_tiny(self):
        model = build_model(Qwen2Config, Qwen2ForCausalLM).to("cuda", torch.bfloat16)
        self.check_backend(model, "cuda", "tiny")


class RoutingTests(unittest.TestCase):
    @torch.inference_mode()
    def test_single_token_prefill_and_restore_on_error(self):
        from transformers import DynamicCache

        model = build_model(Qwen2Config, Qwen2ForCausalLM)
        original = model.config._attn_implementation
        cache = DynamicCache(config=model.config)
        cache.prefill = True
        # CPU 上强制进入 tiny 时必须报错，不能因长度为 1 而误走 Decode。
        with self.assertRaisesRegex(ValueError, "CUDA"):
            PrefillModel(model, "tiny")(
                input_ids=torch.tensor([[1]]),
                past_key_values=cache,
                attention_mask=torch.tensor([[True]]),
            )
        self.assertEqual(model.config._attn_implementation, original)
