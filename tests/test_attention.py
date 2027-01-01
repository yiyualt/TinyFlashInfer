import unittest

import torch
from torch.nn import functional as F

from tinyflashinfer import flash_attention, naive_attention


def inputs(n, dim, device, dtype):
    # 与 RoPE 后的张量一样，序列和头维度经过转置。
    def draw(heads):
        return torch.randn(3, n, heads, dim, device=device, dtype=dtype).transpose(1, 2)

    return draw(4), draw(2), draw(2)


def reference(q, k, v, mask, causal, scale):
    # 去掉填充后逐条计算，用 FP32 SDPA 作独立参照。
    result = torch.zeros_like(q, dtype=torch.float32)
    groups = q.size(1) // k.size(1)
    for i in range(q.size(0)):
        keep = mask[i] if mask is not None else slice(None)
        query = q[i, :, keep].float()
        if query.size(1):
            result[i, :, keep] = F.scaled_dot_product_attention(
                query,
                k[i, :, keep].float().repeat_interleave(groups, dim=0),
                v[i, :, keep].float().repeat_interleave(groups, dim=0),
                is_causal=causal,
                scale=scale,
            )
    return result


class AttentionTests(unittest.TestCase):
    def check_operator(self, operator, device, dtype, tol):
        torch.manual_seed(19)
        for n, d, causal, padded in [
            (1, 8, True, True),
            (64, 64, False, False),
            (137, 80, True, True),
            (129, 128, False, True),
            (33, 256, True, False),
        ]:
            with self.subTest(n=n, dim=d):
                q, k, v = inputs(n, d, device, dtype)
                mask = None
                if padded:
                    starts = torch.tensor([0, n // 2, n], device=device)
                    mask = torch.arange(n, device=device)[None, :] >= starts[:, None]
                else:
                    # 也覆盖 MHA 的相同头数。
                    q = q[:, :2]
                actual = operator(q, k, v, mask=mask, causal=causal, scale=0.125)
                expected = reference(q, k, v, mask, causal, 0.125)
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)
                if padded:
                    self.assertEqual(actual[-1].count_nonzero().item(), 0)

    def test_naive(self):
        self.check_operator(naive_attention, "cpu", torch.float32, 2e-6)

    def test_invalid_inputs_and_no_silent_fallback(self):
        q, k, v = inputs(5, 16, "cpu", torch.float32)
        for operator in (naive_attention, flash_attention):
            with self.assertRaises(ValueError):
                operator(q[:, :3], k, v)
            with self.assertRaises(ValueError):
                operator(q, k, v, mask=torch.ones(3, 5))
            with self.assertRaises(ValueError):
                operator(q[:, :, :1], k, v)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            flash_attention(q, k, v)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要 CUDA BF16"
    )
    def test_triton(self):
        self.check_operator(flash_attention, "cuda", torch.bfloat16, 0.02)
