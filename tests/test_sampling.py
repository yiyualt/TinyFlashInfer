import unittest
from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tests.test_tinyvllm import build_model
from tinyflashinfer import sample
from tinyflashinfer.tinyvllm import PrefillModel

CUDA = torch.cuda.is_available()


def draw(x, backend="torch", **kwargs):
    rng = torch.Generator(device=x.device).manual_seed(99)
    return sample(x, generator=rng, backend=backend, **kwargs)


class SamplingTests(unittest.TestCase):
    def test_invalid_options(self):
        x = torch.ones(2, 3)
        for options in (
            {"top_k": -1},
            {"top_k": 1.5},
            {"top_p": 0},
            {"top_p": 1.1},
            {"temperature": -1},
            {"temperature": float("nan")},
            {"backend": "bad"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                draw(x, **options)
        with self.assertRaisesRegex(ValueError, "logits"):
            draw(x[0])
        with self.assertRaisesRegex(ValueError, "CUDA"):
            draw(x, "tiny")

    def test_greedy_and_masked_scores(self):
        x = torch.tensor([[1.0, 3.0, 3.0], [0.0, 1.0, 4.0]])
        for backend in ["torch", "tiny"]:
            for options in [{"temperature": 0}, {"top_k": 1}]:
                torch.testing.assert_close(draw(x, backend, **options), x.argmax(-1))
        masked = torch.tensor([[-torch.inf, 1.0, -torch.inf]])
        self.assertEqual(draw(masked, top_k=100).tolist(), [1])

    def test_temperature_and_nucleus_distribution(self):
        # 温度 2 将平方后的权重还原为 5:3:2:1。截前 3 个后，p=0.75 保留前 2 个。
        x = (torch.tensor([2.0, 5.0, 1.0, 3.0]).log() * 2).expand(16384, -1)
        for backend in ["torch", "tiny"] if CUDA else ["torch"]:
            data = x.cuda() if backend == "tiny" else x
            ids = draw(data, backend, temperature=2, top_k=3, top_p=0.75)
            freq = ids.cpu().bincount(minlength=4).float() / len(ids)
            self.assertEqual(float(freq[0] + freq[2]), 0)
            torch.testing.assert_close(
                freq, torch.tensor([0.0, 0.625, 0.0, 0.375]), atol=0.02, rtol=0
            )

    def test_exact_cutoff_and_reproducibility(self):
        x = torch.zeros(256, 4)
        for backend in ["torch", "tiny"] if CUDA else ["torch"]:
            data = x.cuda() if backend == "tiny" else x
            rng = torch.Generator(device=data.device).manual_seed(123)
            first = sample(data, backend=backend, top_p=0.5, generator=rng)
            second = sample(data, backend=backend, top_p=0.5, generator=rng)
            self.assertEqual(set(first.tolist()), {0, 1})
            self.assertFalse(torch.equal(first, second))
            rng.manual_seed(123)
            torch.testing.assert_close(
                first, sample(data, backend=backend, top_p=0.5, generator=rng)
            )

    @unittest.skipUnless(CUDA, "需要 CUDA")
    def test_large_vocab_and_partial_blocks(self):
        rng = torch.Generator(device="cuda").manual_seed(11)
        for n in (1, 63, 4096, 4097, 151936):
            x = torch.randn(4, n, device="cuda", dtype=torch.bfloat16, generator=rng)
            for k, p in [(0, 1.0), (0, 0.9), (50, 1.0), (50, 0.9)]:
                with self.subTest(n=n, k=k, p=p):
                    opts = {"top_k": k, "top_p": p, "temperature": 0.8}
                    torch.testing.assert_close(draw(x, "tiny", **opts), draw(x, **opts))
        # 截断点刚好落在第二块尾部，下一项不应进入候选集。
        uniform = torch.zeros(32, 8192, device="cuda")
        torch.testing.assert_close(
            draw(uniform, "tiny", top_p=0.25), draw(uniform, top_p=0.25)
        )

    @unittest.skipUnless(CUDA and find_spec("generate"), "需要 CUDA 和 TinyVllm")
    @torch.inference_mode()
    def test_scheduler(self):
        from generate import Scheduler

        model = build_model(Qwen3Config, Qwen3ForCausalLM).cuda()
        tokenizer = SimpleNamespace(
            eos_token_id=None,
            pad_token_id=0,
            encode=lambda p: list(map(int, p.split())),
            decode=lambda ids, **kwargs: tuple(ids),
        )

        def run(mode):
            sampler = partial(
                sample,
                backend=mode,
                top_k=8,
                top_p=0.85,
                generator=torch.Generator(device="cuda").manual_seed(13),
            )
            scheduler = Scheduler(
                PrefillModel(model, "default"),
                tokenizer,
                2,
                block_size=2,
                num_blocks=8,
                sampler=sampler,
            )
            scheduler.stop_ids.clear()
            for text, length in [("2 3", 5), ("1", 2), ("3 4 5", 3)]:
                scheduler.add_request(text, length)
            outputs = {}
            while scheduler.has_work:
                outputs.update(scheduler.step())
            self.assertEqual(scheduler.pool.num_free_blocks, 8)
            self.assertEqual([len(outputs[i]) for i in range(3)], [5, 2, 3])
            return outputs

        self.assertEqual(run("torch"), run("tiny"))
