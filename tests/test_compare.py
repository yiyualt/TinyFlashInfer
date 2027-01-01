"""使用固定时钟和虚拟请求检查计量逻辑，不加载模型或 GPU。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tinyflashinfer.compare import run_batch


class SequentialScheduler:
    """每轮只给队首请求生成一个 token。"""

    def __init__(self):
        self._waiting = []

    def add_request(self, prompt, length):
        self._waiting.append(
            SimpleNamespace(request_id=len(self._waiting), output_ids=[], limit=length)
        )

    @property
    def has_work(self):
        return bool(self._waiting)

    def step(self):
        req = self._waiting[0]
        # TinyVllm 对最后一个 token 直接解码，已完成的请求不再追加历史。
        if len(req.output_ids) + 1 == req.limit:
            self._waiting.pop(0)
            return {req.request_id: ""}
        req.output_ids.append(1)
        return {}


class ComparisonTests(unittest.TestCase):
    @patch("tinyflashinfer.compare.torch.cuda.synchronize")
    @patch("tinyflashinfer.compare.time.perf_counter")
    def test_queues_and_single_token(self, clock, synchronize):
        clock.side_effect = [9, 10, 11, 13, 15, 20, 22, 24]
        scheduler = SequentialScheduler()
        self.assertEqual(run_batch(scheduler, ["a", "b"], 2), ([1, 4], [2, 6], 6))
        self.assertEqual(run_batch(scheduler, ["a", "b"], 1), ([2, 4], [2, 4], 4))
